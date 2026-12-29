use clap::{Parser, Subcommand};

use superglue::telemetry::{LogFormat, ScrubMode, TelemetryConfig, init_tracing};

#[cfg(feature = "gateway")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser)]
#[command(name = "superglue", version, about = "Superglue CLI")]
struct Cli {
    /// Log level filter (overridden by RUST_LOG env var).
    #[arg(long, default_value = "info", global = true)]
    log_level: String,

    /// OTLP endpoint for span export (e.g. http://localhost:4318).
    /// Requires the crate to be compiled with the `otlp` feature.
    #[arg(long, global = true)]
    otlp_endpoint: Option<String>,

    /// Sensitive field handling in log output: redact (default), hash, allow.
    ///
    /// - redact: replace values with [REDACTED] (safe for production).
    /// - hash:   replace values with [HASH:xxxxxxxx] (debug sessions).
    /// - allow:  print values verbatim (local development only).
    #[arg(long, global = true, default_value = "redact")]
    scrub_mode: String,

    /// Log output format: pretty (human-readable) or json (one JSON object per line).
    #[arg(long, global = true, value_enum, default_value_t = LogFormatArg::Pretty)]
    log_format: LogFormatArg,

    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, Debug, Default, clap::ValueEnum)]
enum LogFormatArg {
    #[default]
    Pretty,
    Json,
}

impl From<LogFormatArg> for LogFormat {
    fn from(a: LogFormatArg) -> Self {
        match a {
            LogFormatArg::Pretty => LogFormat::Pretty,
            LogFormatArg::Json => LogFormat::Json,
        }
    }
}

#[derive(Subcommand)]
enum Command {
    /// Print crate version.
    Version,
    /// Say hello.
    Hello {
        /// Name to greet.
        #[arg(default_value = "world")]
        name: String,
    },
    /// Start the gRPC server (requires `--features grpc`).
    #[cfg(feature = "grpc")]
    Serve {
        /// Address to listen on.
        #[arg(long, default_value = "127.0.0.1:50051")]
        addr: String,

        /// API key forwarded to the LLM provider (can also be set via OPENAI_API_KEY).
        #[arg(long, env = "OPENAI_API_KEY")]
        api_key: String,

        /// LLM provider base URL.
        #[arg(long, default_value = "https://api.openai.com")]
        base_url: String,

        /// Default model name.
        #[arg(long, default_value = "gpt-5.4-nano-2026-03-17-mini")]
        model: String,

        /// Optional bearer token required on inbound gRPC requests.
        #[arg(long, env = "SUPERGLUE_GRPC_TOKEN")]
        auth_token: Option<String>,

        /// PEM certificate chain file for inbound gRPC TLS (requires --tls-key).
        #[arg(long, env = "SUPERGLUE_GRPC_TLS_CERT")]
        tls_cert: Option<std::path::PathBuf>,

        /// PEM private key file for inbound gRPC TLS (requires --tls-cert).
        #[arg(long, env = "SUPERGLUE_GRPC_TLS_KEY")]
        tls_key: Option<std::path::PathBuf>,

        /// Optional PEM client CA bundle to require mTLS client certificates.
        #[arg(long, env = "SUPERGLUE_GRPC_TLS_CLIENT_CA")]
        tls_client_ca: Option<std::path::PathBuf>,
    },
    /// LLM gateway commands (requires `--features gateway`).
    #[cfg(feature = "gateway")]
    Gateway {
        #[command(flatten)]
        db: superglue::gateway::DbArgs,
        #[command(subcommand)]
        command: superglue::gateway::GatewayCommand,
    },
}

#[tokio::main]
async fn main() -> std::process::ExitCode {
    let cli = Cli::parse();

    let scrub_mode_parsed = cli.scrub_mode.parse::<ScrubMode>();
    let scrub_unknown = scrub_mode_parsed.is_err();
    let scrub_mode = scrub_mode_parsed.unwrap_or(ScrubMode::Redact);

    init_tracing(TelemetryConfig {
        otlp_endpoint: cli.otlp_endpoint.clone(),
        log_level: cli.log_level.clone(),
        scrub_mode,
        log_format: cli.log_format.into(),
    });

    if scrub_unknown {
        tracing::warn!(
            scrub_mode = %cli.scrub_mode,
            "unknown --scrub-mode; defaulted to redact"
        );
    }

    match cli.command {
        Command::Version => {
            println!("{}", superglue::version());
        }
        Command::Hello { name } => {
            println!("{}", superglue::greet(&name));
        }
        #[cfg(feature = "grpc")]
        Command::Serve {
            addr,
            api_key,
            base_url,
            model,
            auth_token,
            tls_cert,
            tls_key,
            tls_client_ca,
        } => {
            use secrecy::SecretString;
            use std::sync::Arc;
            use superglue::chat::ChatOptions;
            use superglue::grpc::GrpcAuthConfig;
            use superglue::guardrails::GuardrailRegistry;
            use superglue::hooks::HookRegistry;
            use superglue::http::{ClientConfig, HttpClient};
            use superglue::tools::ToolRegistry;

            superglue::telemetry::metrics::init_metrics();

            let tls_pair = match (tls_cert, tls_key) {
                (Some(cert), Some(key)) => Some((cert, key)),
                (None, None) => None,
                _ => {
                    eprintln!("error: both --tls-cert and --tls-key are required for gRPC TLS");
                    return std::process::ExitCode::FAILURE;
                }
            };
            if tls_client_ca.is_some() && tls_pair.is_none() {
                eprintln!("error: --tls-client-ca requires --tls-cert and --tls-key");
                return std::process::ExitCode::FAILURE;
            }

            let client_ca_pem = match tls_client_ca {
                Some(path) => match std::fs::read(&path) {
                    Ok(bytes) => Some(bytes),
                    Err(e) => {
                        eprintln!("error: read gRPC client CA {}: {e}", path.display());
                        return std::process::ExitCode::FAILURE;
                    }
                },
                None => None,
            };

            let auth = GrpcAuthConfig {
                bearer_token: auth_token.filter(|t| !t.is_empty()).map(SecretString::from),
                client_ca_pem,
            };

            let http = match HttpClient::new(ClientConfig::default()) {
                Ok(client) => Arc::new(client),
                Err(e) => {
                    eprintln!("error: build HttpClient: {e}");
                    return std::process::ExitCode::FAILURE;
                }
            };
            let tools = Arc::new(ToolRegistry::new());
            let hooks = Arc::new(HookRegistry::new());
            let guardrails = Arc::new(GuardrailRegistry::new());

            // Validate that base_url + api_key + model are parseable.
            let _opts = ChatOptions::new(&base_url, &api_key, &model);

            let res = match tls_pair {
                Some((cert_path, key_path)) => {
                    let cert_pem = match std::fs::read(&cert_path) {
                        Ok(bytes) => bytes,
                        Err(e) => {
                            eprintln!("error: read gRPC TLS cert {}: {e}", cert_path.display());
                            return std::process::ExitCode::FAILURE;
                        }
                    };
                    let key_pem = match std::fs::read(&key_path) {
                        Ok(bytes) => bytes,
                        Err(e) => {
                            eprintln!("error: read gRPC TLS key {}: {e}", key_path.display());
                            return std::process::ExitCode::FAILURE;
                        }
                    };
                    superglue::grpc::serve_tls_with_auth(
                        superglue::grpc::GrpcTlsListen {
                            addr: &addr,
                            cert_pem: &cert_pem,
                            key_pem: &key_pem,
                            auth,
                        },
                        http,
                        tools,
                        hooks,
                        guardrails,
                    )
                    .await
                }
                None => {
                    superglue::grpc::serve_with_auth(&addr, auth, http, tools, hooks, guardrails)
                        .await
                }
            };
            if let Err(e) = res {
                tracing::error!(error = %e, "gRPC server error");
                return std::process::ExitCode::FAILURE;
            }
        }
        #[cfg(feature = "gateway")]
        Command::Gateway { db, command } => {
            if matches!(command, superglue::gateway::GatewayCommand::Serve { .. }) {
                superglue::telemetry::metrics::init_metrics();
            }
            if let Err(e) = superglue::gateway::cli::execute(&db, command).await {
                eprintln!("error: {e}");
                return std::process::ExitCode::FAILURE;
            }
        }
    }
    std::process::ExitCode::SUCCESS
}

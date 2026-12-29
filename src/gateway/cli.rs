//! CLI for managing the gateway SQLite database (users, keys, budgets, usage)
//! or a remote gateway admin API over HTTPS.

use std::path::PathBuf;

use clap::{Args, Subcommand};
use serde::Serialize;

use crate::gateway::db::{CreateProfileParams, Database, ProfileRouteStep, UpdateProfileParams};
use crate::gateway::error::{GatewayError, GatewayResult};
use crate::gateway::remote::RemoteClient;
use crate::gateway::{GatewayConfig, serve};

#[derive(Clone, Copy, Debug, Default, clap::ValueEnum)]
pub enum OutputFormat {
    #[default]
    Pretty,
    Json,
}

#[derive(Args, Clone, Debug)]
pub struct DbArgs {
    /// Remote gateway base URL (e.g. https://gateway.example.com).
    /// When set, admin commands use the HTTP API instead of a local SQLite file.
    #[arg(long, env = "SUPERGLUE_GATEWAY_URL")]
    pub url: Option<String>,

    /// Master key for remote admin API calls.
    #[arg(long, env = "GATEWAY_MASTER_KEY")]
    pub master_key: Option<String>,

    /// Path to the gateway SQLite database (local mode only).
    #[arg(long, default_value = "superglue-gateway.db", global = true)]
    pub db: PathBuf,
}

impl DbArgs {
    fn remote_client(&self) -> GatewayResult<RemoteClient> {
        let url = self
            .url
            .clone()
            .filter(|u| !u.is_empty())
            .or_else(|| operator_env_value("SUPERGLUE_GATEWAY_URL"))
            .ok_or_else(|| GatewayError::Internal("remote URL not configured".into()))?;
        let master_key = self
            .master_key
            .clone()
            .filter(|k| !k.is_empty())
            .or_else(|| std::env::var("GATEWAY_MASTER_KEY").ok())
            .or_else(|| operator_env_value("GATEWAY_MASTER_KEY"))
            .filter(|k| !k.is_empty())
            .ok_or_else(|| {
                GatewayError::Internal(
                    "master key is required for remote gateway commands (set GATEWAY_MASTER_KEY or source ~/.superglue/gateway.env)".into(),
                )
            })?;
        RemoteClient::new(&url, &master_key)
    }
}

/// Read a variable from `~/.superglue/gateway.env` (works after `source` without `export`).
fn operator_env_value(name: &str) -> Option<String> {
    let home = std::env::var("HOME").ok()?;
    let path = PathBuf::from(home).join(".superglue/gateway.env");
    let contents = std::fs::read_to_string(path).ok()?;
    for line in contents.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line.strip_prefix("export ").unwrap_or(line);
        let (key, value) = line.split_once('=')?;
        if key.trim() == name {
            let value = value.trim();
            let value = value
                .strip_prefix('"')
                .and_then(|v| v.strip_suffix('"'))
                .or_else(|| value.strip_prefix('\'').and_then(|v| v.strip_suffix('\'')))
                .unwrap_or(value);
            return Some(value.to_string());
        }
    }
    None
}

#[derive(Subcommand, Clone, Debug)]
pub enum GatewayCommand {
    /// Start the HTTP LLM gateway server.
    Serve {
        /// Address to listen on.
        #[arg(long, default_value = "127.0.0.1:8080")]
        addr: String,

        /// Master key for admin operations.
        #[arg(long, env = "GATEWAY_MASTER_KEY")]
        master_key: String,

        /// PEM certificate chain file for inbound HTTPS (requires --tls-key).
        #[arg(long, env = "SUPERGLUE_TLS_CERT")]
        tls_cert: Option<PathBuf>,

        /// PEM private key file for inbound HTTPS (requires --tls-cert).
        #[arg(long, env = "SUPERGLUE_TLS_KEY")]
        tls_key: Option<PathBuf>,

        /// S3 bucket for optional LLM traffic capture (requires `capture` feature).
        #[cfg(feature = "capture")]
        #[arg(long, env = "SUPERGLUE_CAPTURE_S3_BUCKET")]
        capture_s3_bucket: Option<String>,

        /// S3 key prefix for capture objects (default: gateway-capture).
        #[cfg(feature = "capture")]
        #[arg(long, env = "SUPERGLUE_CAPTURE_S3_PREFIX")]
        capture_s3_prefix: Option<String>,
    },
    /// Manage gateway users.
    User {
        #[command(subcommand)]
        command: UserCommand,
    },
    /// Manage virtual API keys and model allowlists.
    Key {
        #[command(subcommand)]
        command: KeyCommand,
    },
    /// Manage budget tiers.
    Budget {
        #[command(subcommand)]
        command: BudgetCommand,
    },
    /// Manage user profiles (models, budget, reasoning defaults).
    Profile {
        #[command(subcommand)]
        command: ProfileCommand,
    },
    /// View usage logs.
    Usage {
        #[command(subcommand)]
        command: UsageCommand,
    },
    /// List models available to an API key.
    Model {
        #[command(subcommand)]
        command: ModelCommand,
    },
    /// Manage self-hosted OpenAI-compatible proxy providers.
    Proxy {
        #[command(subcommand)]
        command: ProxyCommand,
    },
    /// Manage LLM traffic capture encryption keys (requires `capture` feature).
    #[cfg(feature = "capture")]
    Capture {
        #[command(subcommand)]
        command: CaptureCommand,
    },
}

#[cfg(feature = "capture")]
#[derive(Subcommand, Clone, Debug)]
pub enum CaptureCommand {
    /// Generate a hybrid ML-KEM-768 + X25519 capture keypair (`SGPK1` / `SGSK1`).
    Keygen {
        #[arg(long, value_enum, default_value_t = OutputFormat::Pretty)]
        output: OutputFormat,
    },
}

#[derive(Subcommand, Clone, Debug)]
pub enum UserCommand {
    /// Create a user.
    Create {
        /// Unique user identifier.
        #[arg(long)]
        user_id: String,
        /// Display name.
        #[arg(long)]
        alias: Option<String>,
        /// Profile to assign (copies budget from the profile).
        #[arg(long)]
        profile_id: Option<String>,
        #[arg(long, value_enum, default_value_t = OutputFormat::Pretty)]
        output: OutputFormat,
    },
    /// List all users.
    List {
        #[arg(long, value_enum, default_value_t = OutputFormat::Pretty)]
        output: OutputFormat,
    },
    /// Update a user.
    Update {
        #[arg(long)]
        user_id: String,
        #[arg(long)]
        alias: Option<String>,
        #[arg(long)]
        profile_id: Option<String>,
        #[arg(long, value_enum, default_value_t = OutputFormat::Pretty)]
        output: OutputFormat,
    },
    /// Delete a user and revoke all of their API keys.
    Delete {
        #[arg(long)]
        user_id: String,
    },
}

#[derive(Subcommand, Clone, Debug)]
pub enum KeyCommand {
    /// Create a virtual API key (plaintext shown once).
    Create {
        /// User this key belongs to.
        #[arg(long)]
        user_id: String,
        /// Allowed model pattern (repeatable). Omit to inherit from the user's enabled profile.
        #[arg(long = "model")]
        models: Vec<String>,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        expires_at: Option<String>,
        #[arg(long, value_enum, default_value_t = OutputFormat::Pretty)]
        output: OutputFormat,
    },
    /// List virtual keys (never shows full secrets).
    List {
        #[arg(long, value_enum, default_value_t = OutputFormat::Pretty)]
        output: OutputFormat,
    },
    /// Update a virtual key.
    Update {
        #[arg(long)]
        id: String,
        #[arg(long)]
        active: Option<bool>,
        /// Replace allowed model patterns (repeatable).
        #[arg(long = "model")]
        models: Vec<String>,
        #[arg(long)]
        expires_at: Option<String>,
        #[arg(long, value_enum, default_value_t = OutputFormat::Pretty)]
        output: OutputFormat,
    },
    /// Revoke (delete) a virtual key.
    Delete {
        #[arg(long)]
        id: String,
    },
}

#[derive(Subcommand, Clone, Debug)]
pub enum BudgetCommand {
    /// Create a budget tier.
    Create {
        #[arg(long)]
        max_budget: f64,
        #[arg(long)]
        duration_sec: i64,
        /// Reject requests when spend exceeds the budget.
        #[arg(long, default_value_t = true)]
        enforce: bool,
        #[arg(long, value_enum, default_value_t = OutputFormat::Pretty)]
        output: OutputFormat,
    },
    /// List budget tiers.
    List {
        #[arg(long, value_enum, default_value_t = OutputFormat::Pretty)]
        output: OutputFormat,
    },
    /// Update a budget tier.
    Update {
        #[arg(long)]
        id: String,
        #[arg(long)]
        max_budget: Option<f64>,
        #[arg(long)]
        duration_sec: Option<i64>,
        #[arg(long)]
        enforce: Option<bool>,
        #[arg(long, value_enum, default_value_t = OutputFormat::Pretty)]
        output: OutputFormat,
    },
    /// Delete a budget tier (clears budget_id on assigned users).
    Delete {
        #[arg(long)]
        id: String,
    },
}

#[derive(Subcommand, Clone, Debug)]
pub enum ProfileCommand {
    /// Create a user profile.
    Create {
        #[arg(long)]
        name: String,
        #[arg(long)]
        description: Option<String>,
        /// Allowed model pattern (repeatable).
        #[arg(long = "model")]
        models: Vec<String>,
        /// Route step as JSON. Repeat once per step.
        /// Example: {"model":"openai:gpt-4o","until_usd":1,"reasoning_effort":"high"}
        #[arg(long = "route")]
        routes: Vec<String>,
        #[arg(long)]
        budget_id: Option<String>,
        #[arg(long)]
        max_reasoning_effort: Option<String>,
        #[arg(long, default_value_t = true)]
        enabled: bool,
        #[arg(long, value_enum, default_value_t = OutputFormat::Pretty)]
        output: OutputFormat,
    },
    /// List profiles.
    List {
        #[arg(long, value_enum, default_value_t = OutputFormat::Pretty)]
        output: OutputFormat,
    },
    /// Update a profile.
    Update {
        #[arg(long)]
        id: String,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        description: Option<String>,
        #[arg(long = "model")]
        models: Vec<String>,
        /// Route step as JSON. Repeat once per step. Replaces the whole route.
        #[arg(long = "route")]
        routes: Vec<String>,
        /// Remove the route. The profile must still have allowed models.
        #[arg(long)]
        clear_routes: bool,
        #[arg(long)]
        budget_id: Option<String>,
        #[arg(long)]
        max_reasoning_effort: Option<String>,
        #[arg(long)]
        enabled: Option<bool>,
        #[arg(long, value_enum, default_value_t = OutputFormat::Pretty)]
        output: OutputFormat,
    },
    /// Delete a profile (clears profile_id on assigned users).
    Delete {
        #[arg(long)]
        id: String,
    },
}

#[derive(Subcommand, Clone, Debug)]
pub enum ModelCommand {
    /// List model patterns visible to an API key (master key or virtual key).
    List {
        /// API key to query (defaults to master key from env or ~/.superglue/gateway.env).
        #[arg(long)]
        key: Option<String>,
        #[arg(long, value_enum, default_value_t = OutputFormat::Pretty)]
        output: OutputFormat,
    },
}

#[derive(Subcommand, Clone, Debug)]
pub enum ProxyCommand {
    /// Register a self-hosted OpenAI-compatible upstream.
    Create {
        /// Provider prefix used in `slug:model`.
        #[arg(long)]
        slug: String,
        /// Base URL without a trailing `/v1`.
        #[arg(long)]
        base_url: String,
        #[arg(long)]
        label: Option<String>,
        /// Upstream bearer token. Omit it when the server has no key.
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long, default_value_t = true)]
        enabled: bool,
        #[arg(long, value_enum, default_value_t = OutputFormat::Pretty)]
        output: OutputFormat,
    },
    /// List proxy providers. The API key is not printed.
    List {
        #[arg(long, value_enum, default_value_t = OutputFormat::Pretty)]
        output: OutputFormat,
    },
    /// Update a proxy provider.
    Update {
        #[arg(long)]
        slug: String,
        #[arg(long)]
        label: Option<String>,
        #[arg(long)]
        base_url: Option<String>,
        /// Replace the upstream bearer token.
        #[arg(long)]
        api_key: Option<String>,
        /// Remove the stored upstream bearer token.
        #[arg(long, default_value_t = false)]
        clear_api_key: bool,
        #[arg(long)]
        enabled: Option<bool>,
        #[arg(long, value_enum, default_value_t = OutputFormat::Pretty)]
        output: OutputFormat,
    },
    /// Delete a proxy provider.
    Delete {
        #[arg(long)]
        slug: String,
    },
}

#[derive(Subcommand, Clone, Debug)]
pub enum UsageCommand {
    /// List usage log entries.
    List {
        #[arg(long)]
        user_id: Option<String>,
        #[arg(long)]
        key_id: Option<String>,
        #[arg(long, default_value_t = 100)]
        limit: u32,
        #[arg(long, value_enum, default_value_t = OutputFormat::Pretty)]
        output: OutputFormat,
    },
    /// Delete usage rows stored as `$0.00` (old unknown-model estimates).
    PruneZero {
        #[arg(long, value_enum, default_value_t = OutputFormat::Pretty)]
        output: OutputFormat,
    },
}

#[derive(Serialize)]
struct KeyCreateOutput {
    id: String,
    key: String,
    key_prefix: String,
    user_id: String,
    allowed_models: Vec<String>,
}

/// Run a gateway CLI command.
pub async fn execute(db_args: &DbArgs, command: GatewayCommand) -> Result<(), GatewayError> {
    match command {
        GatewayCommand::Serve {
            addr,
            master_key,
            tls_cert,
            tls_key,
            #[cfg(feature = "capture")]
            capture_s3_bucket,
            #[cfg(feature = "capture")]
            capture_s3_prefix,
        } => {
            let tls = crate::gateway::config::TlsConfig::from_parts(tls_cert, tls_key)?;
            #[cfg(feature = "capture")]
            {
                let mut config = GatewayConfig::new(addr, db_args.db.clone(), master_key);
                config.tls = tls;
                config.capture = crate::gateway::capture::CaptureConfig::from_serve_args(
                    &db_args.db,
                    capture_s3_bucket,
                    capture_s3_prefix,
                )?;
                serve(config).await
            }
            #[cfg(not(feature = "capture"))]
            {
                let mut config = GatewayConfig::new(addr, db_args.db.clone(), master_key);
                config.tls = tls;
                serve(config).await
            }
        }
        GatewayCommand::User { command } => {
            if db_args.url.is_some() {
                run_user_remote(db_args, command).await
            } else {
                run_user(&db_args.db, command)
            }
        }
        GatewayCommand::Key { command } => {
            if db_args.url.is_some() {
                run_key_remote(db_args, command).await
            } else {
                run_key(&db_args.db, command)
            }
        }
        GatewayCommand::Budget { command } => {
            if db_args.url.is_some() {
                run_budget_remote(db_args, command).await
            } else {
                run_budget(&db_args.db, command)
            }
        }
        GatewayCommand::Profile { command } => {
            if db_args.url.is_some() {
                run_profile_remote(db_args, command).await
            } else {
                run_profile(&db_args.db, command)
            }
        }
        GatewayCommand::Usage { command } => {
            if db_args.url.is_some() {
                run_usage_remote(db_args, command).await
            } else {
                run_usage(&db_args.db, command)
            }
        }
        GatewayCommand::Model { command } => {
            if model_use_remote(db_args) {
                run_model_remote(db_args, command).await
            } else {
                run_model_local(db_args, command).await
            }
        }
        GatewayCommand::Proxy { command } => {
            if db_args.url.is_some() {
                run_proxy_remote(db_args, command).await
            } else {
                run_proxy(db_args, command)
            }
        }
        #[cfg(feature = "capture")]
        GatewayCommand::Capture { command } => run_capture(command),
    }
}

#[cfg(feature = "capture")]
fn run_capture(command: CaptureCommand) -> GatewayResult<()> {
    use secrecy::ExposeSecret;

    match command {
        CaptureCommand::Keygen { output } => {
            let kp = crate::gateway::capture::CaptureKeyPair::generate()
                .map_err(|e| GatewayError::Internal(format!("capture keygen failed: {e}")))?;
            let public_key = kp.public_key.encode();
            let private_key = kp.private_key.encode();
            #[derive(Serialize)]
            struct KeygenOutput<'a> {
                public_key: &'a str,
                private_key: &'a str,
            }
            let payload = KeygenOutput {
                public_key: &public_key,
                private_key: private_key.expose_secret(),
            };
            print_value(&payload, output, |out| {
                println!("SUPERGLUE_CAPTURE_PUBLIC_KEY={}", out.public_key);
                println!("SUPERGLUE_CAPTURE_PRIVATE_KEY={}", out.private_key);
            });
            Ok(())
        }
    }
}

fn model_use_remote(db_args: &DbArgs) -> bool {
    db_args.url.as_ref().is_some_and(|u| !u.is_empty())
        || operator_env_value("SUPERGLUE_GATEWAY_URL").is_some()
}

fn resolve_list_key(db_args: &DbArgs, key: Option<String>) -> GatewayResult<String> {
    key.filter(|k| !k.is_empty())
        .or_else(|| db_args.master_key.clone())
        .or_else(|| std::env::var("GATEWAY_MASTER_KEY").ok())
        .or_else(|| operator_env_value("GATEWAY_MASTER_KEY"))
        .filter(|k| !k.is_empty())
        .ok_or_else(|| {
            GatewayError::Internal(
                "API key required for model list (--key or GATEWAY_MASTER_KEY)".into(),
            )
        })
}

fn master_key_hash(db_args: &DbArgs) -> GatewayResult<[u8; 32]> {
    let master = db_args
        .master_key
        .clone()
        .or_else(|| std::env::var("GATEWAY_MASTER_KEY").ok())
        .or_else(|| operator_env_value("GATEWAY_MASTER_KEY"))
        .filter(|k| !k.is_empty())
        .ok_or_else(|| {
            GatewayError::Internal(
                "master key required for local model list (GATEWAY_MASTER_KEY)".into(),
            )
        })?;
    Ok(crate::gateway::auth::hash_key(&master))
}

fn open_db(path: &PathBuf) -> GatewayResult<Database> {
    Database::open(path)
}

fn run_user(path: &PathBuf, command: UserCommand) -> GatewayResult<()> {
    let db = open_db(path)?;
    match command {
        UserCommand::Create {
            user_id,
            alias,
            profile_id,
            output,
        } => {
            let user = db.create_user(&user_id, alias.as_deref(), profile_id.as_deref())?;
            print_value(&user, output, |u| {
                println!("Created user {} (spend ${:.4})", u.id, u.spend);
                if let Some(a) = &u.alias {
                    println!("  alias: {a}");
                }
                if let Some(p) = &u.profile_id {
                    println!("  profile_id: {p}");
                }
                if let Some(b) = &u.budget_id {
                    println!("  budget_id (from profile): {b}");
                }
            });
        }
        UserCommand::List { output } => {
            let users = db.list_users()?;
            print_value(&users, output, |users| {
                if users.is_empty() {
                    println!("No users.");
                    return;
                }
                for u in users {
                    println!(
                        "{}  spend=${:.4}  profile={}  budget={}  alias={}",
                        u.id,
                        u.spend,
                        u.profile_id.as_deref().unwrap_or("-"),
                        u.budget_id.as_deref().unwrap_or("-"),
                        u.alias.as_deref().unwrap_or("-"),
                    );
                }
            });
        }
        UserCommand::Update {
            user_id,
            alias,
            profile_id,
            output,
        } => {
            let alias_update = alias.as_ref().map(|a| Some(a.as_str()));
            let profile_update = profile_id.as_ref().map(|p| Some(p.as_str()));
            let user = db.update_user(&user_id, alias_update, profile_update)?;
            print_value(&user, output, |u| {
                println!("Updated user {}", u.id);
            });
        }
        UserCommand::Delete { user_id } => {
            let keys_deleted = db.delete_user(&user_id)?;
            println!("Deleted user {user_id} ({keys_deleted} key(s) revoked)");
        }
    }
    Ok(())
}

fn run_key(path: &PathBuf, command: KeyCommand) -> GatewayResult<()> {
    let db = open_db(path)?;
    match command {
        KeyCommand::Create {
            user_id,
            models,
            name,
            expires_at,
            output,
        } => {
            let mut allowed_models = models;
            let mut metadata_json: Option<String> = None;
            if allowed_models.is_empty() {
                let Some(profile) = db.enabled_profile_for_user(&user_id)? else {
                    return Err(GatewayError::bad_request(
                        "allowed_models must contain at least one pattern (or assign an enabled profile to the user)",
                    ));
                };
                if profile.allowed_models.is_empty() && profile.routes.is_empty() {
                    return Err(GatewayError::bad_request(
                        "allowed_models must contain at least one pattern (or assign an enabled profile to the user)",
                    ));
                }
                allowed_models = profile.allowed_models;
                if let Some(effort) = profile.max_reasoning_effort {
                    metadata_json =
                        Some(serde_json::json!({ "max_reasoning_effort": effort }).to_string());
                }
            }
            let result = db.create_api_key(
                name.as_deref(),
                &user_id,
                &allowed_models,
                expires_at.as_deref(),
                metadata_json.as_deref(),
            )?;
            let out = KeyCreateOutput {
                id: result.id.clone(),
                key: result.plaintext_key.clone(),
                key_prefix: result.key_prefix.clone(),
                user_id: user_id.clone(),
                allowed_models: allowed_models.clone(),
            };
            print_value(&out, output, |o| {
                println!("Created API key (save the key — shown once):");
                println!("  id: {}", o.id);
                println!("  key: {}", o.key);
                println!("  prefix: {}", o.key_prefix);
                println!("  user_id: {}", o.user_id);
                println!("  models: {}", o.allowed_models.join(", "));
            });
        }
        KeyCommand::List { output } => {
            let keys = db.list_api_keys()?;
            print_value(&keys, output, |keys| {
                if keys.is_empty() {
                    println!("No API keys.");
                    return;
                }
                for k in keys {
                    println!(
                        "{}  {}  user={}  active={}  models=[{}]",
                        k.id,
                        k.key_prefix,
                        k.user_id,
                        k.active,
                        k.allowed_models.join(", "),
                    );
                }
            });
        }
        KeyCommand::Update {
            id,
            active,
            models,
            expires_at,
            output,
        } => {
            let models_update = if models.is_empty() {
                None
            } else {
                Some(models.as_slice())
            };
            let expires_update = expires_at.as_ref().map(|e| Some(e.as_str()));
            let key = db.update_api_key(&id, active, models_update, expires_update, None)?;
            print_value(&key, output, |k| {
                println!("Updated key {} ({})", k.id, k.key_prefix);
            });
        }
        KeyCommand::Delete { id } => {
            db.delete_api_key(&id)?;
            println!("Deleted key {id}");
        }
    }
    Ok(())
}

fn run_profile(path: &PathBuf, command: ProfileCommand) -> GatewayResult<()> {
    let db = open_db(path)?;
    match command {
        ProfileCommand::Create {
            name,
            description,
            models,
            routes,
            budget_id,
            max_reasoning_effort,
            enabled,
            output,
        } => {
            let routes = parse_route_steps(&routes)?;
            let profile = db.create_profile(CreateProfileParams {
                name: &name,
                description: description.as_deref(),
                allowed_models: &models,
                routes: &routes,
                budget_id: budget_id.as_deref(),
                max_reasoning_effort: max_reasoning_effort.as_deref(),
                enabled,
            })?;
            print_value(&profile, output, |p| {
                println!(
                    "Created profile {} ({})  models=[{}]  routes=[{}]  budget={}  reasoning={}  enabled={}",
                    p.id,
                    p.name,
                    p.allowed_models.join(", "),
                    format_routes(&p.routes),
                    p.budget_id.as_deref().unwrap_or("-"),
                    p.max_reasoning_effort.as_deref().unwrap_or("-"),
                    p.enabled,
                );
            });
        }
        ProfileCommand::List { output } => {
            let profiles = db.list_profiles()?;
            print_value(&profiles, output, |profiles| {
                if profiles.is_empty() {
                    println!("No profiles.");
                    return;
                }
                for p in profiles {
                    println!(
                        "{}  {}  users={}  budget={}  models=[{}]  routes=[{}]  enabled={}",
                        p.id,
                        p.name,
                        p.user_count,
                        p.budget_id.as_deref().unwrap_or("-"),
                        p.allowed_models.join(", "),
                        format_routes(&p.routes),
                        p.enabled,
                    );
                }
            });
        }
        ProfileCommand::Update {
            id,
            name,
            description,
            models,
            routes,
            clear_routes,
            budget_id,
            max_reasoning_effort,
            enabled,
            output,
        } => {
            let models_update = if models.is_empty() {
                None
            } else {
                Some(models.as_slice())
            };
            let parsed_routes = parse_route_steps(&routes)?;
            let routes_update = route_update(clear_routes, &routes, &parsed_routes)?;
            let profile = db.update_profile(UpdateProfileParams {
                profile_id: &id,
                name: name.as_deref(),
                description: description.as_ref().map(|d| Some(d.as_str())),
                allowed_models: models_update,
                routes: routes_update,
                budget_id: budget_id.as_ref().map(|b| Some(b.as_str())),
                max_reasoning_effort: max_reasoning_effort.as_ref().map(|e| Some(e.as_str())),
                enabled,
            })?;
            print_value(&profile, output, |p| {
                println!("Updated profile {} ({})", p.id, p.name);
            });
        }
        ProfileCommand::Delete { id } => {
            let cleared = db.delete_profile(&id)?;
            println!("Deleted profile {id} ({cleared} user link(s) cleared)");
        }
    }
    Ok(())
}

fn run_budget(path: &PathBuf, command: BudgetCommand) -> GatewayResult<()> {
    let db = open_db(path)?;
    match command {
        BudgetCommand::Create {
            max_budget,
            duration_sec,
            enforce,
            output,
        } => {
            let budget = db.create_budget(max_budget, duration_sec, enforce)?;
            print_value(&budget, output, |b| {
                println!(
                    "Created budget {}  max=${:.2}  duration={}s  enforce={}",
                    b.id, b.max_budget, b.duration_sec, b.enforce
                );
            });
        }
        BudgetCommand::List { output } => {
            let budgets = db.list_budgets()?;
            print_value(&budgets, output, |budgets| {
                if budgets.is_empty() {
                    println!("No budgets.");
                    return;
                }
                for b in budgets {
                    println!(
                        "{}  max=${:.2}  duration={}s  enforce={}",
                        b.id, b.max_budget, b.duration_sec, b.enforce
                    );
                }
            });
        }
        BudgetCommand::Update {
            id,
            max_budget,
            duration_sec,
            enforce,
            output,
        } => {
            let budget = db.update_budget(&id, max_budget, duration_sec, enforce)?;
            print_value(&budget, output, |b| {
                println!(
                    "Updated budget {}  max=${:.2}  duration={}s  enforce={}",
                    b.id, b.max_budget, b.duration_sec, b.enforce
                );
            });
        }
        BudgetCommand::Delete { id } => {
            let users_cleared = db.delete_budget(&id)?;
            println!("Deleted budget {id} (cleared {users_cleared} user assignment(s))");
        }
    }
    Ok(())
}

fn run_usage(path: &PathBuf, command: UsageCommand) -> GatewayResult<()> {
    let db = open_db(path)?;
    match command {
        UsageCommand::List {
            user_id,
            key_id,
            limit,
            output,
        } => {
            let logs = db.list_usage(user_id.as_deref(), key_id.as_deref(), limit)?;
            print_value(&logs, output, |logs| {
                if logs.is_empty() {
                    println!("No usage logs.");
                    return;
                }
                for log in logs {
                    println!(
                        "{}  user={}  model={}  tokens={}/{}  cost=${:.4}  at={}",
                        log.id,
                        log.user_id,
                        log.model,
                        log.prompt_tokens,
                        log.completion_tokens,
                        log.cost_usd,
                        log.created_at,
                    );
                }
            });
        }
        UsageCommand::PruneZero { output } => {
            let deleted = db.delete_zero_cost_usage()?;
            print_value(&serde_json::json!({ "deleted": deleted }), output, |v| {
                let deleted = v["deleted"].as_u64().unwrap_or(0);
                println!("Deleted {deleted} zero-cost usage row(s).");
            });
        }
    }
    Ok(())
}

async fn run_model_local(db_args: &DbArgs, command: ModelCommand) -> GatewayResult<()> {
    match command {
        ModelCommand::List { key, output } => {
            let api_key = resolve_list_key(db_args, key)?;
            let db = open_db(&db_args.db)?;
            let auth =
                crate::gateway::auth::authenticate(&db, &api_key, &master_key_hash(db_args)?)?;
            let http = crate::http::HttpClient::new(crate::http::ClientConfig::default())
                .map_err(|e| GatewayError::Internal(e.to_string()))?;
            let proxy_http = crate::http::HttpClient::new_without_redirects(
                crate::http::ClientConfig::default(),
            )
            .map_err(|e| GatewayError::Internal(e.to_string()))?;
            let credentials = crate::providers::ProviderCredentials::from_env();
            let master = require_master_key(db_args)?;
            let proxies = crate::gateway::proxy_provider::enabled_list_targets(&db, &master)?;
            let models = crate::gateway::model_catalog::list_gateway_models(
                &http,
                &proxy_http,
                &credentials,
                &auth,
                None,
                &proxies,
            )
            .await?;
            print_models(&models, output);
        }
    }
    Ok(())
}

async fn run_model_remote(db_args: &DbArgs, command: ModelCommand) -> GatewayResult<()> {
    match command {
        ModelCommand::List { key, output } => {
            let client = db_args.remote_client()?;
            let api_key = resolve_list_key(db_args, key)?;
            let models = client.list_models(&api_key).await?;
            print_models(&models, output);
        }
    }
    Ok(())
}

fn run_proxy(db_args: &DbArgs, command: ProxyCommand) -> GatewayResult<()> {
    let db = open_db(&db_args.db)?;
    match command {
        ProxyCommand::Create {
            slug,
            base_url,
            label,
            api_key,
            enabled,
            output,
        } => {
            let master = require_master_key(db_args)?;
            let record = crate::gateway::proxy_provider::create_proxy_provider(
                &db,
                &master,
                crate::gateway::proxy_provider::ProxyProviderInput {
                    slug,
                    label,
                    base_url,
                    api_key,
                    enabled,
                },
            )?;
            print_proxy(&record, output, "Created");
        }
        ProxyCommand::List { output } => {
            let rows = db.list_proxy_providers()?;
            print_value(&rows, output, |rows| {
                if rows.is_empty() {
                    println!("No proxy providers.");
                    return;
                }
                for row in rows {
                    println!(
                        "{}  enabled={}  key={}  {}",
                        row.slug,
                        row.enabled,
                        row.key_suffix.as_deref().unwrap_or("-"),
                        row.base_url,
                    );
                }
            });
        }
        ProxyCommand::Update {
            slug,
            label,
            base_url,
            api_key,
            clear_api_key,
            enabled,
            output,
        } => {
            if clear_api_key && api_key.is_some() {
                return Err(GatewayError::bad_request(
                    "pass either --api-key or --clear-api-key",
                ));
            }
            let master = require_master_key(db_args)?;
            let api_key = if clear_api_key {
                Some(String::new())
            } else {
                api_key
            };
            let record = crate::gateway::proxy_provider::update_proxy_provider(
                &db,
                &master,
                &slug,
                crate::gateway::proxy_provider::ProxyProviderChanges {
                    label,
                    base_url,
                    enabled,
                    api_key,
                },
            )?;
            print_proxy(&record, output, "Updated");
        }
        ProxyCommand::Delete { slug } => {
            let _master = require_master_key(db_args)?;
            let deleted = crate::gateway::proxy_provider::delete_proxy_provider(&db, &slug)?;
            println!("Deleted proxy provider {deleted}");
        }
    }
    Ok(())
}

async fn run_proxy_remote(db_args: &DbArgs, command: ProxyCommand) -> GatewayResult<()> {
    let client = db_args.remote_client()?;
    match command {
        ProxyCommand::Create {
            slug,
            base_url,
            label,
            api_key,
            enabled,
            output,
        } => {
            let record = client
                .create_proxy_provider(
                    &slug,
                    label.as_deref(),
                    &base_url,
                    api_key.as_deref(),
                    enabled,
                )
                .await?;
            print_proxy(&record, output, "Created");
        }
        ProxyCommand::List { output } => {
            let rows = client.list_proxy_providers().await?;
            print_value(&rows, output, |rows| {
                if rows.is_empty() {
                    println!("No proxy providers.");
                    return;
                }
                for row in rows {
                    println!(
                        "{}  enabled={}  key={}  {}",
                        row.slug,
                        row.enabled,
                        row.key_suffix.as_deref().unwrap_or("-"),
                        row.base_url,
                    );
                }
            });
        }
        ProxyCommand::Update {
            slug,
            label,
            base_url,
            api_key,
            clear_api_key,
            enabled,
            output,
        } => {
            if clear_api_key && api_key.is_some() {
                return Err(GatewayError::bad_request(
                    "pass either --api-key or --clear-api-key",
                ));
            }
            let api_key = if clear_api_key {
                Some(String::new())
            } else {
                api_key
            };
            let record = client
                .update_proxy_provider(
                    &slug,
                    label.as_deref(),
                    base_url.as_deref(),
                    api_key.as_deref(),
                    enabled,
                )
                .await?;
            print_proxy(&record, output, "Updated");
        }
        ProxyCommand::Delete { slug } => {
            let deleted = client.delete_proxy_provider(&slug).await?;
            println!("Deleted proxy provider {deleted}");
        }
    }
    Ok(())
}

fn print_proxy(record: &crate::gateway::db::ProxyProviderRecord, format: OutputFormat, verb: &str) {
    print_value(record, format, |record| {
        println!("{verb} proxy provider {}", record.slug);
        println!("  label: {}", record.label);
        println!("  base_url: {}", record.base_url);
        println!("  key: {}", record.key_suffix.as_deref().unwrap_or("-"));
        println!("  enabled: {}", record.enabled);
    });
}

fn require_master_key(db_args: &DbArgs) -> GatewayResult<String> {
    db_args
        .master_key
        .clone()
        .or_else(|| std::env::var("GATEWAY_MASTER_KEY").ok())
        .or_else(|| operator_env_value("GATEWAY_MASTER_KEY"))
        .filter(|key| !key.is_empty())
        .ok_or_else(|| {
            GatewayError::Internal(
                "master key required to manage proxy providers (GATEWAY_MASTER_KEY)".into(),
            )
        })
}

fn print_json(value: &(impl Serialize + ?Sized)) {
    match serde_json::to_string_pretty(value) {
        Ok(json) => println!("{json}"),
        Err(err) => eprintln!("error: serialize output: {err}"),
    }
}

fn print_models(models: &[serde_json::Value], format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            print_json(models);
        }
        OutputFormat::Pretty => {
            if models.is_empty() {
                println!("No models.");
                return;
            }
            for model in models {
                println!("{}", model["id"].as_str().unwrap_or("-"));
            }
        }
    }
}

fn print_value<T: Serialize>(value: &T, format: OutputFormat, pretty: impl FnOnce(&T)) {
    match format {
        OutputFormat::Json => {
            print_json(value);
        }
        OutputFormat::Pretty => pretty(value),
    }
}

async fn run_user_remote(db_args: &DbArgs, command: UserCommand) -> GatewayResult<()> {
    let client = db_args.remote_client()?;
    match command {
        UserCommand::Create {
            user_id,
            alias,
            profile_id,
            output,
        } => {
            let user = client
                .create_user(&user_id, alias.as_deref(), profile_id.as_deref())
                .await?;
            print_value(&user, output, |u| {
                println!("Created user {} (spend ${:.4})", u.id, u.spend);
                if let Some(a) = &u.alias {
                    println!("  alias: {a}");
                }
                if let Some(p) = &u.profile_id {
                    println!("  profile_id: {p}");
                }
                if let Some(b) = &u.budget_id {
                    println!("  budget_id (from profile): {b}");
                }
            });
        }
        UserCommand::List { output } => {
            let users = client.list_users().await?;
            print_value(&users, output, |users| {
                if users.is_empty() {
                    println!("No users.");
                    return;
                }
                for u in users {
                    println!(
                        "{}  spend=${:.4}  profile={}  budget={}  alias={}",
                        u.id,
                        u.spend,
                        u.profile_id.as_deref().unwrap_or("-"),
                        u.budget_id.as_deref().unwrap_or("-"),
                        u.alias.as_deref().unwrap_or("-"),
                    );
                }
            });
        }
        UserCommand::Update {
            user_id,
            alias,
            profile_id,
            output,
        } => {
            let user = client
                .update_user(
                    &user_id,
                    alias.as_deref(),
                    profile_id.as_ref().map(|p| Some(p.as_str())),
                )
                .await?;
            print_value(&user, output, |u| {
                println!("Updated user {}", u.id);
            });
        }
        UserCommand::Delete { user_id } => {
            let result = client.delete_user(&user_id).await?;
            let keys_deleted = result.keys_deleted;
            println!("Deleted user {user_id} ({keys_deleted} key(s) revoked)");
        }
    }
    Ok(())
}

async fn run_profile_remote(db_args: &DbArgs, command: ProfileCommand) -> GatewayResult<()> {
    let client = db_args.remote_client()?;
    match command {
        ProfileCommand::Create {
            name,
            description,
            models,
            routes,
            budget_id,
            max_reasoning_effort,
            enabled,
            output,
        } => {
            let routes = parse_route_steps(&routes)?;
            let profile = client
                .create_profile(CreateProfileParams {
                    name: &name,
                    description: description.as_deref(),
                    allowed_models: &models,
                    routes: &routes,
                    budget_id: budget_id.as_deref(),
                    max_reasoning_effort: max_reasoning_effort.as_deref(),
                    enabled,
                })
                .await?;
            print_value(&profile, output, |p| {
                println!(
                    "Created profile {} ({})  models=[{}]  routes=[{}]  budget={}  reasoning={}  enabled={}",
                    p.id,
                    p.name,
                    p.allowed_models.join(", "),
                    format_routes(&p.routes),
                    p.budget_id.as_deref().unwrap_or("-"),
                    p.max_reasoning_effort.as_deref().unwrap_or("-"),
                    p.enabled,
                );
            });
        }
        ProfileCommand::List { output } => {
            let profiles = client.list_profiles().await?;
            print_value(&profiles, output, |profiles| {
                if profiles.is_empty() {
                    println!("No profiles.");
                    return;
                }
                for p in profiles {
                    println!(
                        "{}  {}  users={}  budget={}  models=[{}]  routes=[{}]  enabled={}",
                        p.id,
                        p.name,
                        p.user_count,
                        p.budget_id.as_deref().unwrap_or("-"),
                        p.allowed_models.join(", "),
                        format_routes(&p.routes),
                        p.enabled,
                    );
                }
            });
        }
        ProfileCommand::Update {
            id,
            name,
            description,
            models,
            routes,
            clear_routes,
            budget_id,
            max_reasoning_effort,
            enabled,
            output,
        } => {
            let models_update = if models.is_empty() {
                None
            } else {
                Some(models.as_slice())
            };
            let parsed_routes = parse_route_steps(&routes)?;
            let routes_update = route_update(clear_routes, &routes, &parsed_routes)?;
            let profile = client
                .update_profile(UpdateProfileParams {
                    profile_id: &id,
                    name: name.as_deref(),
                    description: description.as_ref().map(|d| Some(d.as_str())),
                    allowed_models: models_update,
                    routes: routes_update,
                    budget_id: budget_id.as_ref().map(|b| Some(b.as_str())),
                    max_reasoning_effort: max_reasoning_effort.as_ref().map(|e| Some(e.as_str())),
                    enabled,
                })
                .await?;
            print_value(&profile, output, |p| {
                println!("Updated profile {} ({})", p.id, p.name);
            });
        }
        ProfileCommand::Delete { id } => {
            let result = client.delete_profile(&id).await?;
            println!(
                "Deleted profile {} ({} user link(s) cleared)",
                result.deleted, result.users_cleared
            );
        }
    }
    Ok(())
}

async fn run_key_remote(db_args: &DbArgs, command: KeyCommand) -> GatewayResult<()> {
    let client = db_args.remote_client()?;
    match command {
        KeyCommand::Create {
            user_id,
            models,
            name,
            expires_at,
            output,
        } => {
            let created: serde_json::Value = client
                .create_key(&user_id, &models, name.as_deref(), expires_at.as_deref())
                .await?;
            print_value(&created, output, |v| {
                println!("Created API key (save the key — shown once):");
                println!("  id: {}", v["id"].as_str().unwrap_or("-"));
                println!("  key: {}", v["key"].as_str().unwrap_or("-"));
                println!("  prefix: {}", v["key_prefix"].as_str().unwrap_or("-"));
                println!("  user_id: {}", v["user_id"].as_str().unwrap_or("-"));
                if let Some(models) = v["allowed_models"].as_array() {
                    let joined: Vec<_> = models.iter().filter_map(|m| m.as_str()).collect();
                    println!("  models: {}", joined.join(", "));
                }
            });
        }
        KeyCommand::List { output } => {
            let keys = client.list_keys().await?;
            print_value(&keys, output, |keys| {
                if keys.is_empty() {
                    println!("No API keys.");
                    return;
                }
                for k in keys {
                    println!(
                        "{}  {}  user={}  active={}  models=[{}]",
                        k.id,
                        k.key_prefix,
                        k.user_id,
                        k.active,
                        k.allowed_models.join(", "),
                    );
                }
            });
        }
        KeyCommand::Update {
            id,
            active,
            models,
            expires_at,
            output,
        } => {
            let models_update = if models.is_empty() {
                None
            } else {
                Some(models.as_slice())
            };
            let key = client
                .update_key(
                    &id,
                    active,
                    models_update,
                    expires_at.as_ref().map(|e| Some(e.as_str())),
                    None,
                )
                .await?;
            print_value(&key, output, |k| {
                println!("Updated key {} ({})", k.id, k.key_prefix);
            });
        }
        KeyCommand::Delete { id } => {
            client.delete_key(&id).await?;
            println!("Deleted key {id}");
        }
    }
    Ok(())
}

async fn run_budget_remote(db_args: &DbArgs, command: BudgetCommand) -> GatewayResult<()> {
    let client = db_args.remote_client()?;
    match command {
        BudgetCommand::Create {
            max_budget,
            duration_sec,
            enforce,
            output,
        } => {
            let budget = client
                .create_budget(max_budget, duration_sec, enforce)
                .await?;
            print_value(&budget, output, |b| {
                println!(
                    "Created budget {}  max=${:.2}  duration={}s  enforce={}",
                    b.id, b.max_budget, b.duration_sec, b.enforce
                );
            });
        }
        BudgetCommand::List { output } => {
            let budgets = client.list_budgets().await?;
            print_value(&budgets, output, |budgets| {
                if budgets.is_empty() {
                    println!("No budgets.");
                    return;
                }
                for b in budgets {
                    println!(
                        "{}  max=${:.2}  duration={}s  enforce={}",
                        b.id, b.max_budget, b.duration_sec, b.enforce
                    );
                }
            });
        }
        BudgetCommand::Update {
            id,
            max_budget,
            duration_sec,
            enforce,
            output,
        } => {
            let budget = client
                .update_budget(&id, max_budget, duration_sec, enforce)
                .await?;
            print_value(&budget, output, |b| {
                println!(
                    "Updated budget {}  max=${:.2}  duration={}s  enforce={}",
                    b.id, b.max_budget, b.duration_sec, b.enforce
                );
            });
        }
        BudgetCommand::Delete { id } => {
            let result = client.delete_budget(&id).await?;
            print_value(&result, OutputFormat::Pretty, |r| {
                let users_cleared = r.get("users_cleared").and_then(|v| v.as_u64()).unwrap_or(0);
                println!("Deleted budget {id} (cleared {users_cleared} user assignment(s))");
            });
        }
    }
    Ok(())
}

async fn run_usage_remote(db_args: &DbArgs, command: UsageCommand) -> GatewayResult<()> {
    let client = db_args.remote_client()?;
    match command {
        UsageCommand::List {
            user_id,
            key_id,
            limit,
            output,
        } => {
            let logs = client
                .list_usage(user_id.as_deref(), key_id.as_deref(), limit)
                .await?;
            print_value(&logs, output, |logs| {
                if logs.is_empty() {
                    println!("No usage logs.");
                    return;
                }
                for log in logs {
                    println!(
                        "{}  user={}  model={}  tokens={}/{}  cost=${:.4}  at={}",
                        log.id,
                        log.user_id,
                        log.model,
                        log.prompt_tokens,
                        log.completion_tokens,
                        log.cost_usd,
                        log.created_at,
                    );
                }
            });
        }
        UsageCommand::PruneZero { output } => {
            let result = client.prune_zero_cost_usage().await?;
            print_value(&result, output, |v| {
                let deleted = v["deleted"].as_u64().unwrap_or(0);
                println!("Deleted {deleted} zero-cost usage row(s).");
            });
        }
    }
    Ok(())
}

fn parse_route_steps(raw: &[String]) -> GatewayResult<Vec<ProfileRouteStep>> {
    raw.iter()
        .map(|step| {
            serde_json::from_str(step)
                .map_err(|err| GatewayError::bad_request(format!("invalid --route JSON: {err}")))
        })
        .collect()
}

fn format_routes(routes: &[ProfileRouteStep]) -> String {
    if routes.is_empty() {
        return "-".into();
    }
    routes
        .iter()
        .map(|step| {
            let cap = step
                .until_usd
                .map(|amount| format!("${amount}"))
                .unwrap_or_else(|| "rest".into());
            let effort = step.reasoning_effort.as_deref().unwrap_or("-");
            format!("{} until {cap} reasoning {effort}", step.model)
        })
        .collect::<Vec<_>>()
        .join(" | ")
}

fn route_update<'a>(
    clear_routes: bool,
    raw: &[String],
    parsed: &'a [ProfileRouteStep],
) -> GatewayResult<Option<&'a [ProfileRouteStep]>> {
    if clear_routes && !raw.is_empty() {
        return Err(GatewayError::bad_request(
            "pass --clear-routes or --route, not both",
        ));
    }
    if clear_routes || !parsed.is_empty() {
        Ok(Some(parsed))
    } else {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::fixture::Fixture as _;

    #[test]
    fn user_create_and_list() {
        let dir = tempfile::tempdir().or_fail();
        let db_path = dir.path().join("cli.db");
        let db = Database::open(&db_path).or_fail();
        db.create_user("alice", Some("Alice"), None).or_fail();
        let users = db.list_users().or_fail();
        assert_eq!(users.len(), 1);
        assert_eq!(users[0].id, "alice");
    }
}

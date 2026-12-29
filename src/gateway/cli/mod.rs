//! CLI for managing the gateway SQLite database (users, keys, budgets, usage)
//! or a remote gateway admin API over HTTPS.

use std::path::PathBuf;

use clap::{Args, Subcommand};
use serde::Serialize;

use crate::gateway::db::{CreateProfileParams, Database, ProfileRouteStep, UpdateProfileParams};
use crate::gateway::error::{GatewayError, GatewayResult};
use crate::gateway::remote::RemoteClient;
use crate::gateway::{GatewayConfig, serve};

mod key;
mod proxy;
mod remote_budget;
mod remote_profile;
mod route;
mod types;

pub use route::execute;
pub use types::{ModelCommand, ProxyCommand, UsageCommand};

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

#[cfg(test)]
mod tests;

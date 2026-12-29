use super::*;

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
pub(super) struct KeyCreateOutput {
    pub(super) id: String,
    pub(super) key: String,
    pub(super) key_prefix: String,
    pub(super) user_id: String,
    pub(super) allowed_models: Vec<String>,
}

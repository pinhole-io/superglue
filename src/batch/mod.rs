//! Batch chat completions: run many prompts concurrently with a shared HTTP
//! client and tool registry.
//!
//! # Quick-start
//!
//! ```rust,no_run
//! use std::sync::Arc;
//! use superglue::batch::{BatchConfig, BatchRequest, batch_complete};
//! use superglue::chat::ChatOptions;
//! use superglue::guardrails::GuardrailRegistry;
//! use superglue::hooks::HookRegistry;
//! use superglue::http::{ClientConfig, HttpClient};
//! use superglue::tools::ToolRegistry;
//!
//! async fn example() -> Result<(), Box<dyn std::error::Error>> {
//!     let http = Arc::new(HttpClient::new(ClientConfig::default())?);
//!     let registry = Arc::new(ToolRegistry::new());
//!     let hooks = Arc::new(HookRegistry::new());
//!     let guardrails = Arc::new(GuardrailRegistry::new());
//!     let options = ChatOptions::new("https://api.openai.com", "sk-...", "gpt-5.4-nano-2026-03-17-mini");
//!
//!     let requests = vec![
//!         BatchRequest::new("What is the capital of France?"),
//!         BatchRequest::new("What is 2 + 2?"),
//!     ];
//!
//!     let response = batch_complete(http, registry, hooks, guardrails, requests, &options, BatchConfig::default())
//!         .await?;
//!
//!     println!("{}/{} succeeded", response.successful, response.total_requests);
//!     Ok(())
//! }
//! ```

use std::collections::HashMap;
use std::fmt;
use std::str::FromStr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use tracing::info;

use crate::cancel::CancellationToken;
use crate::chat::{ChatOptions, complete_with_tools};
use crate::guardrails::GuardrailRegistry;
use crate::hooks::{HookContext, HookRegistry, HookStage};
use crate::http::HttpClient;
use crate::openai::{ChatMessage, ResponseFormat};
use crate::proto;
use crate::tools::ToolRegistry;

mod complete;

pub use complete::batch_complete;

// ---------------------------------------------------------------------------
// Error strategy
// ---------------------------------------------------------------------------

/// How the batch handles per-request failures.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ErrorStrategy {
    /// Collect all results, including failures. Failed items have `success = false`. (default)
    #[default]
    Continue,
    /// Return only successful results; silently drop failures.
    Skip,
    /// Abort as soon as any request fails and return an error.
    FailFast,
}

/// Unknown batch error strategy string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownErrorStrategy(pub String);

impl fmt::Display for UnknownErrorStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unknown error strategy '{}'", self.0)
    }
}

impl std::error::Error for UnknownErrorStrategy {}

impl FromStr for ErrorStrategy {
    type Err = UnknownErrorStrategy;

    /// Parse from a case-insensitive string (`"continue"`, `"skip"`, `"fail_fast"`).
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "continue" => Ok(Self::Continue),
            "skip" => Ok(Self::Skip),
            "fail_fast" | "failfast" => Ok(Self::FailFast),
            _ => Err(UnknownErrorStrategy(s.to_string())),
        }
    }
}

// ---------------------------------------------------------------------------
// Request / config
// ---------------------------------------------------------------------------

/// A single item in a batch.
#[derive(Debug, Clone)]
pub struct BatchRequest {
    /// Optional caller-supplied identifier. Auto-generated if `None`.
    pub id: Option<String>,
    /// The user message to send.
    pub prompt: String,
    /// Per-request system prompt. Overrides [`ChatOptions::system_prompt`] when set.
    pub system_prompt: Option<String>,
    /// When set, these messages replace the text prompt.
    pub messages: Option<Vec<ChatMessage>>,
    /// Per-request output schema. Copied onto that item's chat options.
    pub response_format: Option<ResponseFormat>,
    /// Arbitrary key-value data passed through to [`BatchResult::metadata`].
    pub metadata: HashMap<String, serde_json::Value>,
}

impl BatchRequest {
    /// Create a minimal request with just a prompt.
    pub fn new(prompt: impl Into<String>) -> Self {
        BatchRequest {
            id: None,
            prompt: prompt.into(),
            system_prompt: None,
            messages: None,
            response_format: None,
            metadata: HashMap::new(),
        }
    }

    /// Assign a caller-supplied ID.
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// Override the system prompt for this request only.
    pub fn with_system_prompt(mut self, sp: impl Into<String>) -> Self {
        self.system_prompt = Some(sp.into());
        self
    }

    /// Send these messages instead of the text prompt.
    pub fn with_messages(mut self, messages: Vec<ChatMessage>) -> Self {
        self.messages = Some(messages);
        self
    }

    /// Constrain this item's reply to `format`.
    pub fn with_response_format(mut self, format: ResponseFormat) -> Self {
        self.response_format = Some(format);
        self
    }
}

/// Configuration for [`batch_complete`].
#[derive(Debug, Clone)]
pub struct BatchConfig {
    /// Maximum number of in-flight completion calls at once (default 5).
    pub max_concurrent: usize,
    /// How to handle per-request failures (default [`ErrorStrategy::Continue`]).
    pub error_strategy: ErrorStrategy,
    /// Per-request total timeout (connect + response body). Overrides the
    /// `HttpClient`'s configured timeout when set.
    pub timeout: Option<Duration>,
    /// Per-request connect timeout. Overrides the `HttpClient`'s configured
    /// connect timeout when set.
    pub connect_timeout: Option<Duration>,
    /// Optional cancellation token. When cancelled, all in-flight and pending
    /// batch items are aborted and [`BatchError::Cancelled`] is returned.
    pub cancel: Option<CancellationToken>,
}

impl Default for BatchConfig {
    fn default() -> Self {
        BatchConfig {
            max_concurrent: 5,
            error_strategy: ErrorStrategy::Continue,
            timeout: None,
            connect_timeout: None,
            cancel: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Result types
// ---------------------------------------------------------------------------

/// Outcome of a single item in a batch.
#[derive(Debug, Clone)]
pub struct BatchResult {
    /// Identifier for this request (auto-generated if not supplied).
    pub id: String,
    /// Whether the completion succeeded.
    pub success: bool,
    /// Assistant response text (set on success).
    pub content: Option<String>,
    /// Error message (set on failure).
    pub error: Option<String>,
    /// Number of completion HTTP calls made for this item.
    pub rounds: u32,
    /// Token usage from the final completion call.
    pub usage: Option<proto::Usage>,
    /// Wall-clock seconds for this item (including retries).
    pub elapsed_secs: f64,
    /// Caller-supplied metadata passed through from [`BatchRequest::metadata`].
    pub metadata: HashMap<String, serde_json::Value>,
}

/// Aggregate outcome of a [`batch_complete`] call.
#[derive(Debug, Clone)]
pub struct BatchResponse {
    /// Per-item results (order matches input unless [`ErrorStrategy::Skip`] is used).
    pub results: Vec<BatchResult>,
    /// Total number of input requests (before any filtering).
    pub total_requests: usize,
    /// Number of items with `success = true`.
    pub successful: usize,
    /// Number of items with `success = false`.
    pub failed: usize,
    /// Total wall-clock seconds for the whole batch.
    pub elapsed_secs: f64,
    /// Sum of token usage across all successful completions.
    pub total_usage: Option<proto::Usage>,
}

// ---------------------------------------------------------------------------
// Batch error
// ---------------------------------------------------------------------------

/// Errors returned by [`batch_complete`].
#[derive(Debug)]
pub enum BatchError {
    /// A request failed and [`ErrorStrategy::FailFast`] was active.
    FailFast { id: String, message: String },
    /// The concurrency infrastructure failed (should never happen in practice).
    Internal(String),
    /// The batch was cancelled via the [`BatchConfig::cancel`] token.
    Cancelled,
}

impl std::fmt::Display for BatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BatchError::FailFast { id, message } => {
                write!(f, "batch aborted on request '{id}': {message}")
            }
            BatchError::Internal(msg) => write!(f, "batch internal error: {msg}"),
            BatchError::Cancelled => write!(f, "batch cancelled"),
        }
    }
}

impl std::error::Error for BatchError {}

// ---------------------------------------------------------------------------
// Internal task result
// ---------------------------------------------------------------------------

/// Carries the original error string alongside the task index for FailFast.
struct TaskOutcome {
    idx: usize,
    result: BatchResult,
}

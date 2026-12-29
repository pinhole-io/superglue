//! Chat options, prompt blocks, and the completion outcome.

use super::TransitionLog;
use super::reasoning;
use std::borrow::Cow;
use std::collections::hash_map::DefaultHasher;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use serde_json::Value;

use crate::cancel::CancellationToken;
use crate::context::SummarizeContextConfig;
use crate::events::StatusEmitter;
use crate::openai::{
    ChatMessage, ContentPart, MessageContent, ResponseFormat, StopSequence, ToolChoice,
};
use crate::proto;
use crate::tools::{ActiveToolSet, CodeLimits, ToolMode, ToolRegistry, ToolSpec};

mod chat;
mod types;

pub use chat::{conversation_messages_for_client, prompt_prefix_hash};
pub(crate) use chat::{
    fallback_turn_context_row, into_conversation_messages_for_client, log_prefix_guard,
    notify_llm_payload, terminal_assistant_for_history,
};
pub use types::{CompletionOutcome, LlmPayloadObserver, LlmPayloadSnapshot};

pub(crate) async fn refresh_available_tools(
    registry: &ToolRegistry,
    known_specs: &mut Vec<ToolSpec>,
    active_set: &mut ActiveToolSet,
    mode: ToolMode,
) -> bool {
    let Some(available_specs) = registry
        .specs_if_changed(known_specs, &mut active_set.registry_revision)
        .await
    else {
        return false;
    };

    let rev = active_set.registry_revision;
    let was_routed = active_set.routed;
    let keep_router = active_set.has_router();
    let prior_allowlist = if was_routed {
        Some(active_set.code_allowlist())
    } else {
        None
    };
    *known_specs = available_specs.clone();
    *active_set = ActiveToolSet::new(available_specs, mode);
    active_set.registry_revision = rev;
    if let Some(allowlist) = prior_allowlist {
        active_set.restore_routed_names(&allowlist, keep_router);
    }
    true
}

/// Callback for a compact context block appended after a condensed tool round.
#[derive(Clone)]
pub struct ContextBlockProvider(Arc<dyn Fn() -> String + Send + Sync>);

impl ContextBlockProvider {
    pub fn new(provider: impl Fn() -> String + Send + Sync + 'static) -> Self {
        Self(Arc::new(provider))
    }

    pub fn render(&self) -> String {
        (self.0)()
    }
}

impl fmt::Debug for ContextBlockProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ContextBlockProvider(..)")
    }
}

/// Callback for low-volume context lifecycle diagnostics.
#[derive(Clone)]
pub struct ContextEventLogger(Arc<dyn Fn(String) + Send + Sync>);

impl ContextEventLogger {
    pub fn new(logger: impl Fn(String) + Send + Sync + 'static) -> Self {
        Self(Arc::new(logger))
    }

    pub fn log(&self, event: impl Into<String>) {
        (self.0)(event.into());
    }
}

impl fmt::Debug for ContextEventLogger {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ContextEventLogger(..)")
    }
}

/// One section of the system prompt. Anthropic uses [`SystemPromptBlock::cache`] for
/// `cache_control: { type: "ephemeral" }`; OpenAI/xAI/Groq benefit from stable ordering.
#[derive(Debug, Clone)]
pub struct SystemPromptBlock {
    pub text: String,
    /// When true, Anthropic requests mark this block (and preceding tools) cacheable.
    pub cache: bool,
}

impl SystemPromptBlock {
    #[must_use]
    pub fn cached(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            cache: true,
        }
    }

    #[must_use]
    pub fn uncached(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            cache: false,
        }
    }
}

/// Whether [`ChatOptions`] include a configured system prompt (legacy or blocks).
#[must_use]
#[cfg(test)]
pub(crate) fn has_system_prompt(options: &ChatOptions) -> bool {
    options.system_prompt.is_some()
        || options
            .system_prompt_blocks
            .as_ref()
            .is_some_and(|blocks| !blocks.is_empty())
}

/// Concatenated system prompt for diagnostics and Responses `instructions`.
#[must_use]
pub(crate) fn effective_system_prompt(options: &ChatOptions) -> Option<String> {
    if let Some(blocks) = &options.system_prompt_blocks {
        let joined = blocks
            .iter()
            .map(|b| b.text.as_str())
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join("\n\n");
        if joined.is_empty() {
            None
        } else {
            Some(joined)
        }
    } else {
        options.system_prompt.clone()
    }
}

/// Count of leading `system` rows [`prepend_system_messages`] will inject.
#[must_use]
pub(crate) fn injected_system_prefix_count(options: &ChatOptions) -> usize {
    if let Some(blocks) = &options.system_prompt_blocks {
        blocks.iter().filter(|b| !b.text.is_empty()).count()
    } else if options
        .system_prompt
        .as_ref()
        .is_some_and(|s| !s.is_empty())
    {
        1
    } else {
        0
    }
}

/// Prepend configured system blocks. Returns the number of rows injected.
pub(crate) fn prepend_system_messages(
    options: &ChatOptions,
    messages: &mut Vec<ChatMessage>,
) -> usize {
    let before = messages.len();
    if let Some(blocks) = &options.system_prompt_blocks {
        for block in blocks {
            if !block.text.is_empty() {
                messages.push(ChatMessage::text("system", &block.text));
            }
        }
    } else if let Some(sp) = &options.system_prompt
        && !sp.is_empty()
    {
        messages.push(ChatMessage::text("system", sp));
    }
    messages.len() - before
}

const TURN_CONTEXT_OPEN: &str = "<turn_context>";
const TURN_CONTEXT_CLOSE: &str = "</turn_context>";

#[derive(Debug)]
enum TurnContextAnchor {
    User(usize),
    AfterPrefix(usize),
}

/// Volatile prompt blocks rendered once and pinned to the user row that opened a completion.
#[derive(Debug, Default)]
pub(crate) struct TurnContext {
    pinned: Option<(String, TurnContextAnchor)>,
}

/// Provider and model settings for [`complete_with_tools`].
///
/// All fields beyond `base_url`, `api_key`, `model`, and `max_tool_rounds` are forwarded
/// directly to the OpenAI `POST /v1/chat/completions` body when set.
#[derive(Debug, Clone)]
pub struct ChatOptions {
    /// e.g. `https://api.openai.com` (no trailing slash required).
    pub base_url: String,
    /// API key. Stored as [`secrecy::SecretString`] — never appears in `Debug` output or logs.
    pub api_key: secrecy::SecretString,
    pub model: String,
    /// Maximum **HTTP completion** calls (each can include tool follow-up rounds).
    pub max_tool_rounds: u32,
    /// Prepended as a `"system"` message before all caller messages when set.
    pub system_prompt: Option<String>,
    /// Structured system sections (stable cached prefix first, dynamic tail after).
    /// When set, takes precedence over [`Self::system_prompt`] for message prepending.
    pub system_prompt_blocks: Option<Vec<SystemPromptBlock>>,
    /// Volatile turn context (todos, memory), joined into one `<turn_context>` block at the
    /// start of the user message that opens the completion. Without a user message the
    /// block follows the stable system prefix. Returned client messages never include it.
    pub volatile_suffix_blocks: Option<Vec<SystemPromptBlock>>,
    /// Sticky cache routing key (OpenAI `prompt_cache_key`, xAI Responses).
    pub prompt_cache_key: Option<String>,

    // --- Sampling ---
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub n: Option<u32>,

    // --- Token limits ---
    pub max_completion_tokens: Option<u32>,
    /// Maximum characters per tool-result message in chat history.
    /// `0` keeps the full result. That is the default.
    pub tool_result_max_chars: usize,

    // --- Penalties ---
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,

    // --- Stop sequences ---
    pub stop: Option<StopSequence>,

    // --- Output format ---
    pub response_format: Option<ResponseFormat>,

    // --- Tool control ---
    pub tool_choice: Option<ToolChoice>,
    /// Forwarded to the chat Completions API when set. Omitting (`None`) leaves provider defaults.
    /// **Local** tool execution uses concurrent dispatch regardless — see the `join_all` path in [`complete_with_tools`].
    pub parallel_tool_calls: Option<bool>,

    // --- Logprobs ---
    pub logprobs: Option<bool>,
    pub top_logprobs: Option<u32>,

    // --- Determinism / storage ---
    pub seed: Option<i64>,
    pub store: Option<bool>,

    // --- Service ---
    pub service_tier: Option<String>,

    // --- Reasoning models (o1/o3/o4) ---
    pub reasoning_effort: Option<String>,
    /// Responses API reasoning summary verbosity (`detailed` by default).
    pub reasoning_summary: reasoning::ReasoningSummaryLevel,

    /// JSON object merged into the chat completion request body after typed fields.
    pub extra_json: Option<Value>,

    /// Optional fan-out emitter for typed process events (`llm_call_*`, `tool_call_*`).
    pub status_emitter: Option<Arc<StatusEmitter>>,

    /// Optional observer invoked before each LLM HTTP call with the full message list.
    pub llm_payload_observer: Option<LlmPayloadObserver>,

    // --- Correlation ---
    /// Caller-supplied request identifier used for tracing and correlation.
    /// Auto-generated as a UUID v4 if `None` when the request is executed.
    pub request_id: Option<String>,

    // --- Cooperative cancellation ---
    /// When set, all HTTP calls in this request check the token and return
    /// [`ChatError::Cancelled`] immediately if it has been cancelled.
    pub cancel: Option<CancellationToken>,

    /// Optional ordered model list (primary first). On eligible HTTP failures after retries,
    /// the next model is attempted.
    pub model_fallback: Option<crate::fallback::ModelFallbackChain>,

    /// Multi-provider API keys (when set, used instead of legacy `api_key` / `base_url` alone).
    pub provider_credentials: Option<Arc<crate::providers::ProviderCredentials>>,

    // --- Context optimization (GlueLLM parity) ---
    pub tool_mode: ToolMode,
    pub tool_route_model: Option<String>,
    pub code_limits: CodeLimits,
    pub condense_tool_messages: bool,
    /// Warning: when true, tool-round condensing may rewrite the leading system
    /// row and destroy the prompt-cache prefix. Keep off unless you accept a miss.
    pub aaak_tool_condensing: bool,
    pub summarize_context: SummarizeContextConfig,
    pub aaak_compression_enabled: bool,
    pub aaak_compression_model: Option<String>,
    /// Optional compact context block appended after each condensed tool round.
    pub context_block_provider: Option<ContextBlockProvider>,
    /// Optional sink for context lifecycle diagnostics.
    pub context_event_logger: Option<ContextEventLogger>,

    /// Session image cache used to turn tool `vision.image_hash` results into multimodal input.
    pub image_store: Option<Arc<tokio::sync::Mutex<crate::images::ImageStore>>>,
    /// Opt-in sink for replayable steps of the unary tool loops. Audit sets it per call.
    pub transition_log: Option<TransitionLog>,
    /// When the tool-round cap is reached after a tool round, make one call with no tools.
    pub answer_after_tool_cap: bool,
}

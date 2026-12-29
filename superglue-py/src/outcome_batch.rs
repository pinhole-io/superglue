use super::*;

// ---------------------------------------------------------------------------
// PyCompletionOutcome
// ---------------------------------------------------------------------------

/// Result returned by [`Client.complete`].
///
/// Attributes:
///   content (str | None): final assistant text.
///   rounds (int): number of HTTP completion calls made.
///   usage (dict | None): token usage {"prompt_tokens", "completion_tokens", "total_tokens"}.
///   request_id (str): correlation ID (UUID v4 auto-generated or caller-supplied).
///   messages (list[dict]): caller-visible chat history after this turn (no synthetic system row).
#[pyclass(name = "CompletionOutcome")]
pub(crate) struct PyCompletionOutcome {
    #[pyo3(get)]
    pub(crate) content: Option<String>,
    #[pyo3(get)]
    pub(crate) rounds: u32,
    /// Token usage as a Python dict, or None when the provider didn't return it.
    #[pyo3(get)]
    pub(crate) usage: Option<Py<PyAny>>,
    #[pyo3(get)]
    pub(crate) request_id: String,
    #[pyo3(get)]
    pub(crate) model_used: String,
    #[pyo3(get)]
    pub(crate) messages: Py<PyAny>,
}

// ---------------------------------------------------------------------------
// PyStreamOutcome
// ---------------------------------------------------------------------------

/// Result returned by [`Client.stream`].
///
/// Attributes:
///   content (str): full accumulated assistant text.
///   finish_reason (str | None): why the stream stopped (e.g. "stop", "length").
///   usage (dict | None): token usage when `include_usage` was enabled.
///   request_id (str): correlation ID (UUID v4 auto-generated or caller-supplied).
#[pyclass(name = "StreamOutcome")]
pub(crate) struct PyStreamOutcome {
    #[pyo3(get)]
    pub(crate) content: String,
    #[pyo3(get)]
    pub(crate) finish_reason: Option<String>,
    #[pyo3(get)]
    pub(crate) usage: Option<Py<PyAny>>,
    #[pyo3(get)]
    pub(crate) request_id: String,
}

/// Result returned by [`Client.complete_response`] and [`Client.stream_response`].
#[pyclass(name = "ResponseOutcome")]
pub(crate) struct PyResponseOutcome {
    #[pyo3(get)]
    pub(crate) id: String,
    #[pyo3(get)]
    pub(crate) content: Option<String>,
    #[pyo3(get)]
    pub(crate) rounds: u32,
    #[pyo3(get)]
    pub(crate) usage: Option<Py<PyAny>>,
    #[pyo3(get)]
    pub(crate) request_id: String,
    #[pyo3(get)]
    pub(crate) model_used: String,
}

/// Result returned by [`Client.stream_response`].
#[pyclass(name = "ResponseStreamOutcome")]
pub(crate) struct PyResponseStreamOutcome {
    #[pyo3(get)]
    pub(crate) id: String,
    #[pyo3(get)]
    pub(crate) content: String,
    #[pyo3(get)]
    pub(crate) usage: Option<Py<PyAny>>,
    #[pyo3(get)]
    pub(crate) request_id: String,
    #[pyo3(get)]
    pub(crate) model_used: String,
}

#[pyclass(name = "_RustStatusEmitter", from_py_object)]
#[derive(Clone)]
pub(crate) struct PyStatusEmitter {
    pub(crate) inner: Arc<StatusEmitter>,
}

// ---------------------------------------------------------------------------
// PyClient
// ---------------------------------------------------------------------------

/// High-level client: create once, register tools, call `complete()`.
///
/// Args:
///   api_key (str): Provider API key.
///   model (str): Model identifier (default "gpt-5.4-nano-2026-03-17-mini").
///   base_url (str): API base URL (default "https://api.openai.com").
///   system_prompt (str | None): System message prepended to every conversation.
///   max_tool_rounds (int): Maximum completion calls per turn (default 16).
///   max_retries (int): Maximum retry attempts on transient errors (default 3).
///   retry_initial_delay_ms (int): Initial backoff delay in milliseconds (default 1000).
///   retry_max_delay_ms (int): Maximum backoff delay in milliseconds (default 6000).
///   retry_multiplier (float): Exponential backoff multiplier (default 3.0).
///   requests_per_second (int | None): Optional QPS cap; None means unlimited (default None).
///   timeout_secs (int): Total per-request timeout in seconds (default 60).
///   connect_timeout_secs (int): Connection timeout in seconds (default 30).
///   pool_max_idle_per_host (int): Max idle keep-alive connections per host in the
///     connection pool (default 50).
///   pool_idle_timeout_secs (int | None): Seconds before an idle connection is evicted
///     from the pool. None uses reqwest's default of 90 s (default None).
#[pyclass(name = "Client")]
pub(crate) struct PyClient {
    pub(crate) options: ChatOptions,
    pub(crate) registry: Arc<ToolRegistry>,
    pub(crate) hooks: Arc<HookRegistry>,
    pub(crate) guardrails: Arc<GuardrailRegistry>,
    pub(crate) http: Arc<HttpClient>,
    pub(crate) status_emitter: Option<Arc<StatusEmitter>>,
    pub(crate) max_upload_bytes: usize,
    pub(crate) mcp_sessions: Mutex<Vec<Arc<McpSession>>>,
}

#[pyclass(name = "UploadedFile")]
pub(crate) struct PyUploadedFile {
    #[pyo3(get)]
    pub(crate) provider: String,
    #[pyo3(get)]
    pub(crate) file_id: String,
    #[pyo3(get)]
    pub(crate) filename: String,
    #[pyo3(get)]
    pub(crate) bytes: usize,
    #[pyo3(get)]
    pub(crate) purpose: String,
}

// ---------------------------------------------------------------------------
// Conversation (multi-turn)
// ---------------------------------------------------------------------------

/// Stateful chat session sharing a :class:`Client`'s tools, hooks, and HTTP pool.
///
/// Args:
///   client (Client): Source for model settings, tools, hooks, and guardrails.
#[pyclass(name = "Conversation")]
pub(crate) struct PyConversation {
    pub(crate) options: ChatOptions,
    pub(crate) registry: Arc<ToolRegistry>,
    pub(crate) hooks: Arc<HookRegistry>,
    pub(crate) guardrails: Arc<GuardrailRegistry>,
    pub(crate) http: Arc<HttpClient>,
    pub(crate) turns: Mutex<Vec<ChatMessage>>,
}

// ---------------------------------------------------------------------------
// Batch types
// ---------------------------------------------------------------------------

/// A single request in a batch.
///
/// Attributes:
///   prompt (str): The user message.
///   id (str | None): Optional caller-supplied identifier.
///   system_prompt (str | None): Per-request system prompt override.
#[pyclass(name = "BatchRequest")]
pub(crate) struct PyBatchRequest {
    #[pyo3(get, set)]
    pub(crate) prompt: String,
    #[pyo3(get, set)]
    pub(crate) id: Option<String>,
    #[pyo3(get, set)]
    pub(crate) system_prompt: Option<String>,
}

/// Outcome of a single item in a batch.
///
/// Attributes:
///   id (str): Request identifier.
///   success (bool): Whether the completion succeeded.
///   content (str | None): Assistant response text.
///   error (str | None): Error message on failure.
///   rounds (int): Number of completion HTTP calls.
///   usage (dict | None): Token usage.
///   elapsed_secs (float): Wall-clock seconds for this item.
#[pyclass(name = "BatchResult")]
pub(crate) struct PyBatchResult {
    #[pyo3(get)]
    pub(crate) id: String,
    #[pyo3(get)]
    pub(crate) success: bool,
    #[pyo3(get)]
    pub(crate) content: Option<String>,
    #[pyo3(get)]
    pub(crate) error: Option<String>,
    #[pyo3(get)]
    pub(crate) rounds: u32,
    #[pyo3(get)]
    pub(crate) usage: Option<Py<PyAny>>,
    #[pyo3(get)]
    pub(crate) elapsed_secs: f64,
}

/// Aggregate outcome of a batch call.
///
/// Attributes:
///   results (list[BatchResult]): Per-item results.
///   total_requests (int): Total number of input requests.
///   successful (int): Number that succeeded.
///   failed (int): Number that failed.
///   elapsed_secs (float): Total wall-clock seconds.
///   total_usage (dict | None): Aggregated token usage.
#[pyclass(name = "BatchResponse")]
pub(crate) struct PyBatchResponse {
    #[pyo3(get)]
    pub(crate) results: Vec<Py<PyBatchResult>>,
    #[pyo3(get)]
    pub(crate) total_requests: usize,
    #[pyo3(get)]
    pub(crate) successful: usize,
    #[pyo3(get)]
    pub(crate) failed: usize,
    #[pyo3(get)]
    pub(crate) elapsed_secs: f64,
    #[pyo3(get)]
    pub(crate) total_usage: Option<Py<PyAny>>,
}

// ---------------------------------------------------------------------------
// Module
// ---------------------------------------------------------------------------
// AgentSpec Python binding
// ---------------------------------------------------------------------------

/// Declarative configuration for a superglue agent.
///
/// Args:
///   name (str): Unique identifier for this agent (used in logs).
///   persona (str): Personality / role description.
///   goals (list[str]): What the agent aims to achieve.
///   constraints (list[str]): Rules the agent must not violate.
///   model (str): LLM model override (e.g. "gpt-5.4-nano-2026-03-17"). Empty string keeps
///     the default from the Client.
///   max_tool_rounds (int): Max tool-call iterations per run (default 16).
///   max_output_retries (int): Max output-guardrail retries (default 3).
///   system_prompt (str | None): Verbatim system prompt — skips compilation
///     of persona/goals/constraints when set.
#[pyclass(name = "AgentSpec", from_py_object)]
#[derive(Clone)]
pub(crate) struct PyAgentSpec {
    pub(crate) inner: AgentSpec,
}

// ---------------------------------------------------------------------------
// AgentEngine Python binding
// ---------------------------------------------------------------------------

/// Execution engine for a superglue agent.
///
/// Compiles the agent's persona/goals/constraints into a system prompt and
/// runs `complete_with_tools` (or `stream_complete`) with that prompt
/// pre-injected. Hooks and guardrails registered on this engine are layered
/// on top of the underlying pipeline.
///
/// Args:
///   spec (AgentSpec): The agent's configuration.
///   api_key (str): OpenAI-compatible API key.
///   base_url (str): API base URL (default: https://api.openai.com).
///   model (str): Model to use when spec.model is empty (default: gpt-5.4-nano-2026-03-17-mini).
///   max_retries (int): HTTP retry attempts (default 3).
///   requests_per_second (int | None): QPS cap (default unlimited).
///   timeout_secs (int): Total request timeout seconds (default 60).
///   connect_timeout_secs (int): TCP connect timeout seconds (default 30).
#[pyclass(name = "AgentEngine")]
pub(crate) struct PyAgentEngine {
    pub(crate) spec: AgentSpec,
    pub(crate) base_options: ChatOptions,
    pub(crate) registry: Arc<ToolRegistry>,
    pub(crate) hooks: Arc<HookRegistry>,
    pub(crate) guardrails: Arc<GuardrailRegistry>,
    pub(crate) http: Arc<HttpClient>,
    pub(crate) status_emitter: Option<Arc<StatusEmitter>>,
}

// ---------------------------------------------------------------------------

#[pyfunction]
pub(crate) fn version() -> &'static str {
    superglue::version()
}

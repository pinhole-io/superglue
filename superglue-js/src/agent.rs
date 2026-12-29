use super::*;

#[napi]
#[derive(Clone)]
pub struct StatusEmitterJs {
    pub(crate) inner: Arc<SgStatusEmitter>,
}

// ---------------------------------------------------------------------------
// N-API objects
// ---------------------------------------------------------------------------

#[napi(object)]
pub struct CompletionOutcomeJs {
    pub content: Option<String>,
    pub rounds: u32,
    pub usage: Option<Value>,
    pub request_id: String,
    pub model_used: String,
    pub messages: Value,
}

#[napi(object)]
pub struct ResponseOutcomeJs {
    pub id: String,
    pub content: Option<String>,
    pub rounds: u32,
    pub usage: Option<Value>,
    pub request_id: String,
    pub model_used: String,
}

#[napi(object)]
pub struct ResponseStreamOutcomeJs {
    pub id: String,
    pub content: String,
    pub usage: Option<Value>,
    pub request_id: String,
    pub model_used: String,
}

#[napi(object)]
pub struct StreamOutcomeJs {
    pub content: String,
    pub finish_reason: Option<String>,
    pub usage: Option<Value>,
    pub request_id: String,
}

#[napi(object)]
pub struct BatchRequestJs {
    pub prompt: String,
    pub id: Option<String>,
    pub system_prompt: Option<String>,
}

#[napi(object)]
pub struct BatchResultJs {
    pub id: String,
    pub success: bool,
    pub content: Option<String>,
    pub error: Option<String>,
    pub rounds: u32,
    pub usage: Option<Value>,
    pub elapsed_secs: f64,
}

#[napi(object)]
pub struct BatchResponseJs {
    pub results: Vec<BatchResultJs>,
    pub total_requests: u32,
    pub successful: u32,
    pub failed: u32,
    pub elapsed_secs: f64,
    pub total_usage: Option<Value>,
}

/// Optional fields for [`AgentSpecJs::new`].
#[napi(object)]
#[derive(Default)]
pub struct AgentSpecInit {
    pub goals: Option<Vec<String>>,
    pub constraints: Option<Vec<String>>,
    pub model: Option<String>,
    pub max_tool_rounds: Option<u32>,
    pub max_output_retries: Option<u32>,
    pub system_prompt: Option<String>,
    pub reasoning_effort: Option<String>,
}

#[napi]
#[derive(Clone)]
pub struct AgentSpecJs {
    pub(crate) inner: AgentSpec,
}

#[napi(object)]
pub struct UploadedFileJs {
    pub provider: String,
    pub file_id: String,
    pub filename: String,
    pub bytes: u32,
    pub purpose: String,
}

#[napi]
#[derive(Clone)]
pub struct Client {
    pub(crate) inner: Arc<ClientState>,
}

/// Optional fields for [`Client::new`] after `apiKey` and `model`.
#[napi(object)]
#[derive(Default)]
pub struct ClientInit {
    pub base_url: Option<String>,
    pub system_prompt: Option<String>,
    pub max_tool_rounds: Option<u32>,
    pub max_retries: Option<u32>,
    pub retry_initial_delay_ms: Option<u32>,
    pub retry_max_delay_ms: Option<u32>,
    pub retry_multiplier: Option<f64>,
    pub requests_per_second: Option<u32>,
    pub timeout_secs: Option<i64>,
    pub connect_timeout_secs: Option<i64>,
    pub max_output_retries: Option<u32>,
    pub pool_max_idle_per_host: Option<u32>,
    pub pool_idle_timeout_secs: Option<i64>,
    pub reasoning_effort: Option<String>,
    pub model_fallback_models: Option<Vec<String>>,
    pub api_keys: Option<HashMap<String, String>>,
    pub requests_per_second_for: Option<HashMap<String, u32>>,
    pub max_upload_bytes: Option<u32>,
    pub tool_mode: Option<String>,
    pub tool_route_model: Option<String>,
    pub condense_tool_messages: Option<bool>,
    pub aaak_tool_condensing: Option<bool>,
    pub summarize_context_enabled: Option<bool>,
    pub summarize_context_threshold: Option<u32>,
    pub summarize_context_keep_recent: Option<u32>,
    pub aaak_compression_enabled: Option<bool>,
    pub aaak_compression_model: Option<String>,
}

#[napi]
pub struct Conversation {
    pub(crate) state: Arc<ClientState>,
    pub(crate) turns: std::sync::Mutex<Vec<ChatMessage>>,
}

#[napi(js_name = "AgentEngine")]
#[derive(Clone)]
pub struct JsAgentEngine {
    pub(crate) spec: AgentSpec,
    pub(crate) base_options: ChatOptions,
    pub(crate) registry: Arc<ToolRegistry>,
    pub(crate) hooks: Arc<HookRegistry>,
    pub(crate) guardrails: Arc<GuardrailRegistry>,
    pub(crate) http: Arc<HttpClient>,
}

/// Optional fields for [`JsAgentEngine::new`].
#[napi(object)]
#[derive(Default)]
pub struct AgentEngineInit {
    pub base_url: Option<String>,
    pub model: Option<String>,
    pub max_retries: Option<u32>,
    pub retry_initial_delay_ms: Option<u32>,
    pub retry_max_delay_ms: Option<u32>,
    pub retry_multiplier: Option<f64>,
    pub requests_per_second: Option<u32>,
    pub timeout_secs: Option<i64>,
    pub connect_timeout_secs: Option<i64>,
    pub pool_max_idle_per_host: Option<u32>,
    pub pool_idle_timeout_secs: Option<i64>,
    pub reasoning_effort: Option<String>,
}

#[napi(js_name = "version")]
pub fn version_string() -> &'static str {
    superglue::version()
}

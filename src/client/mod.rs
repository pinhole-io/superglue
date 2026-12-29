//! High-level [`Client`] — bundles HTTP, chat options, tools, hooks, and guardrails.
//!
//! Mirrors the `Client` type exposed by Python, JavaScript, and Kotlin bindings.

mod bootstrap;

use std::collections::HashMap;
use std::sync::Arc;

use std::time::Duration;
use thiserror::Error;
#[cfg(feature = "mcp")]
use tokio::sync::Mutex;

use crate::agents::{AgentEngine, AgentSpec};
use crate::audit::{AuditStore, RunRecorder, now_ms};
use crate::batch::{BatchConfig, BatchError, BatchRequest, BatchResponse, batch_complete};
use crate::chat::{
    ChatError, ChatOptions, CompletionOutcome, Conversation, StreamCallbacks, StreamOutcome,
    StreamToolOutcome, complete_with_tools, stream_complete, stream_complete_with_tools,
};
use crate::context::SummarizeContextConfig;
use crate::events::{StatusEmitter, StatusSubscriber};
use crate::fallback::{FallbackPolicy, ModelFallbackChain};
use crate::graph::{Graph, GraphError, GraphRun};
use crate::guardrails::{
    BlocklistAction, BlocklistGuardrail, GuardrailConfig, GuardrailHandler, GuardrailRegistry,
    GuardrailStage, LengthStrategy, MaxLengthGuardrail, PiiRedactGuardrail,
};
use crate::hooks::{HookConfig, HookErrorStrategy, HookRegistry, HookStage};
use crate::http::{Error as HttpError, HttpClient};
use crate::openai::ChatMessage;
use crate::responses::{
    ResponseError, ResponseOutcome, ResponseStreamOutcome,
    complete_with_tools as complete_response_with_tools,
    stream_complete_with_tools as stream_responses_with_tools,
    stream_response as stream_response_api,
};
use crate::tools::{CodeLimits, Tool, ToolInvokeError, ToolMode, ToolRegistry};
use serde_json::Value;

pub use bootstrap::{
    BindingBootstrap, BindingBootstrapConfig, bootstrap_from_parts, provider_id_from_str,
};

mod guardrail_complete;
mod many;
mod mcp_graph;
mod tool;

const DEFAULT_MODEL: &str = "gpt-5.4-nano-2026-03-17-mini";
const DEFAULT_BASE_URL: &str = "https://api.openai.com";

/// Errors from [`ClientBuilder::build`] and [`Client::from_env`].
#[derive(Debug, Error)]
pub enum ClientBuildError {
    #[error("api_key is required")]
    MissingApiKey,
    #[error("missing API key for provider {0}")]
    MissingProviderKey(crate::providers::ProviderId),
    #[error(transparent)]
    Http(#[from] HttpError),
}

/// Per-call overrides for [`Client::complete`], [`Client::stream`], etc.
#[derive(Debug, Clone, Default)]
pub struct CallOptions {
    pub request_id: Option<String>,
    pub reasoning_effort: Option<String>,
    pub timeout: Option<Duration>,
    pub connect_timeout: Option<Duration>,
}

struct ClientAudit {
    recorder: Arc<RunRecorder>,
    ready: tokio::sync::OnceCell<()>,
}

struct ClientInner {
    options: ChatOptions,
    registry: Arc<ToolRegistry>,
    hooks: Arc<HookRegistry>,
    guardrails: Arc<GuardrailRegistry>,
    http: Arc<HttpClient>,
    max_upload_bytes: usize,
    audit: Option<ClientAudit>,
    #[cfg(feature = "mcp")]
    mcp_sessions: Mutex<Vec<Arc<crate::mcp::McpSession>>>,
}

/// Bundled superglue client for completions, streaming, batch, tools, hooks, and agents.
#[derive(Clone)]
pub struct Client {
    inner: Arc<ClientInner>,
}

/// Builder for [`Client`] with binding-aligned defaults.
#[derive(Debug, Clone)]
pub struct ClientBuilder {
    api_key: Option<String>,
    model: String,
    base_url: String,
    system_prompt: Option<String>,
    max_tool_rounds: u32,
    max_retries: u32,
    retry_initial_delay_ms: u64,
    retry_max_delay_ms: u64,
    retry_multiplier: f64,
    requests_per_second: Option<u32>,
    timeout: Duration,
    connect_timeout: Duration,
    max_output_retries: u32,
    pool_max_idle_per_host: usize,
    pool_idle_timeout: Option<Duration>,
    reasoning_effort: Option<String>,
    status_emitter: Option<Arc<StatusEmitter>>,
    model_fallback: Option<ModelFallbackChain>,
    provider_credentials: Option<crate::providers::ProviderCredentials>,
    provider_qps: HashMap<crate::providers::ProviderId, u32>,
    max_upload_bytes: usize,
    tool_mode: ToolMode,
    tool_route_model: Option<String>,
    code_limits: CodeLimits,
    condense_tool_messages: bool,
    aaak_tool_condensing: bool,
    summarize_context: SummarizeContextConfig,
    aaak_compression_enabled: bool,
    aaak_compression_model: Option<String>,
    audit_store: Option<Arc<dyn AuditStore>>,
    tool_result_max_chars: Option<usize>,
}

impl Default for ClientBuilder {
    fn default() -> Self {
        ClientBuilder {
            api_key: None,
            model: DEFAULT_MODEL.to_string(),
            base_url: DEFAULT_BASE_URL.to_string(),
            system_prompt: None,
            max_tool_rounds: 16,
            max_retries: crate::http::DEFAULT_MAX_RETRIES,
            retry_initial_delay_ms: crate::http::DEFAULT_INITIAL_INTERVAL_MS,
            retry_max_delay_ms: crate::http::DEFAULT_MAX_INTERVAL_MS,
            retry_multiplier: crate::http::DEFAULT_MULTIPLIER,
            requests_per_second: None,
            timeout: Duration::from_secs(60),
            connect_timeout: Duration::from_secs(30),
            max_output_retries: 3,
            pool_max_idle_per_host: 50,
            pool_idle_timeout: None,
            reasoning_effort: None,
            status_emitter: None,
            model_fallback: None,
            provider_credentials: None,
            provider_qps: HashMap::new(),
            max_upload_bytes: crate::files::default_max_upload_bytes(),
            tool_mode: ToolMode::default(),
            tool_route_model: None,
            code_limits: CodeLimits::default(),
            condense_tool_messages: false,
            aaak_tool_condensing: false,
            summarize_context: SummarizeContextConfig::default(),
            aaak_compression_enabled: false,
            aaak_compression_model: None,
            audit_store: None,
            tool_result_max_chars: None,
        }
    }
}

/// Multi-turn chat using a shared [`Client`] registry and options.
pub struct ClientConversation {
    inner: Arc<ClientInner>,
    conversation: Conversation,
}

impl ClientConversation {
    pub fn push_user(&mut self, text: impl Into<String>) {
        self.conversation.push_user(text);
    }

    /// Push a user message that may contain file and image parts.
    pub fn push_user_message(&mut self, message: ChatMessage) {
        self.conversation.push_user_message(message);
    }

    pub async fn complete(&mut self, call: CallOptions) -> Result<CompletionOutcome, ChatError> {
        let http = effective_http(&self.inner.http, call.timeout, call.connect_timeout)?;
        let mut options = finalize_call_options(&self.inner.options, &call);
        attach_transition_log(&self.inner, &mut options);
        ensure_client_audit_ready(&self.inner).await;
        let started_at_ms = now_ms();
        let result = self
            .conversation
            .complete(
                &http,
                &self.inner.registry,
                &self.inner.hooks,
                &self.inner.guardrails,
                &options,
            )
            .await;
        record_chat_audit(&self.inner, &result, &options, started_at_ms).await;
        result
    }

    /// Stream one turn. `on_delta` receives reply text. `on_reasoning_delta` receives thinking text.
    ///
    /// OpenAI uses the Responses stream so a reasoning summary can arrive while tools stay enabled.
    /// Other providers use chat completions. The caller-visible history is replaced on success.
    pub async fn stream<FO, FR>(
        &mut self,
        call: CallOptions,
        on_delta: FO,
        on_reasoning_delta: FR,
    ) -> Result<StreamToolOutcome, ChatError>
    where
        FO: FnMut(String) + Send,
        FR: FnMut(String) + Send,
    {
        let http = effective_http(&self.inner.http, call.timeout, call.connect_timeout)?;
        let options = finalize_call_options(&self.inner.options, &call);
        ensure_client_audit_ready(&self.inner).await;
        let messages = self.conversation.messages.clone();
        let openai = crate::providers::parse_model_ref(&options.model).provider
            == crate::providers::ProviderId::OpenAi;
        let outcome = if openai {
            stream_responses_with_tools(
                &http,
                &self.inner.registry,
                &self.inner.hooks,
                &self.inner.guardrails,
                messages,
                &options,
                StreamCallbacks::new(on_delta, on_reasoning_delta),
            )
            .await
            .map_err(ChatError::from)?
        } else {
            stream_complete_with_tools(
                &http,
                &self.inner.registry,
                &self.inner.hooks,
                &self.inner.guardrails,
                messages,
                &options,
                StreamCallbacks::new(on_delta, on_reasoning_delta),
            )
            .await?
        };
        self.conversation.messages = outcome.messages.clone();
        Ok(outcome)
    }
}

fn finalize_call_options(base: &ChatOptions, call: &CallOptions) -> ChatOptions {
    let mut options = base.clone();
    if let Some(id) = &call.request_id {
        options.request_id = Some(id.clone());
    }
    if let Some(re) = &call.reasoning_effort {
        options.reasoning_effort = Some(re.clone());
    }
    options
}

/// Give an audited call a request id and a step log. Streams stay unrecorded.
fn attach_transition_log(inner: &ClientInner, options: &mut ChatOptions) {
    let Some(audit) = inner.audit.as_ref() else {
        return;
    };
    options
        .request_id
        .get_or_insert_with(|| uuid::Uuid::new_v4().to_string());
    options.transition_log = Some(audit.recorder.transition_log(options));
}

async fn record_chat_audit(
    inner: &ClientInner,
    result: &Result<CompletionOutcome, ChatError>,
    options: &ChatOptions,
    started_at_ms: i64,
) {
    let Some(audit) = inner.audit.as_ref() else {
        return;
    };
    match result {
        Ok(outcome) => {
            audit
                .recorder
                .record_chat_completion(outcome, options, started_at_ms)
                .await;
        }
        Err(error) => {
            record_audit_failure(inner, options, crate::chat::chat_error_class(error)).await;
        }
    }
}

async fn record_audit_failure(inner: &ClientInner, options: &ChatOptions, error_type: &str) {
    if let (Some(audit), Some(request_id)) = (inner.audit.as_ref(), options.request_id.as_deref()) {
        audit.recorder.record_failure(request_id, error_type).await;
    }
}

fn response_error_class(error: &ResponseError) -> &'static str {
    match error {
        ResponseError::Chat(chat) => crate::chat::chat_error_class(chat),
        ResponseError::Http(_) => "http",
        ResponseError::Serde(_) => "serialization",
        ResponseError::NoOutput => "no_output",
        ResponseError::MaxToolRounds(_) => "max_tool_rounds",
        ResponseError::Cancelled => "cancelled",
        ResponseError::StreamFailed(_) => "stream_failed",
    }
}

async fn ensure_client_audit_ready(inner: &ClientInner) {
    let Some(audit) = inner.audit.as_ref() else {
        return;
    };
    audit
        .ready
        .get_or_init(|| async {
            for stage in RunRecorder::all_stages() {
                inner
                    .hooks
                    .add(
                        stage,
                        HookConfig {
                            name: "audit".into(),
                            error_strategy: HookErrorStrategy::Skip,
                            handler: Arc::clone(&audit.recorder)
                                as Arc<dyn crate::hooks::HookHandler>,
                        },
                    )
                    .await;
            }
            if let Some(emitter) = &inner.options.status_emitter {
                emitter
                    .subscribe(Arc::clone(&audit.recorder) as Arc<dyn StatusSubscriber>)
                    .await;
            }
        })
        .await;
}

fn effective_http(
    base: &Arc<HttpClient>,
    timeout: Option<Duration>,
    connect_timeout: Option<Duration>,
) -> Result<Arc<HttpClient>, HttpError> {
    if timeout.is_none() && connect_timeout.is_none() {
        return Ok(Arc::clone(base));
    }
    let t = timeout.unwrap_or(base.config.timeout);
    let ct = connect_timeout.unwrap_or(base.config.connect_timeout);
    Ok(Arc::new(base.clone_with_timeouts(t, ct)?))
}

//! OpenAI Responses API (`POST /v1/responses`) with tool loop and `previous_response_id` threading.

use std::borrow::Cow;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::Instant;

use tokio::time::{Duration, sleep};

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;
use tracing::instrument;

use crate::chat::{
    ChatError, ChatOptions, DispatchCtx, StreamCallbacks, StreamToolHandlers, StreamToolOutcome,
    TurnContext, condense_tool_round, conversation_messages_for_client, credentials_for,
    dispatch_one, effective_system_prompt, estimate_context_chars, fail_partial,
    injected_system_prefix_count, into_conversation_messages_for_client, log_prefix_guard,
    maybe_summarize_messages, new_tool_loop_guard, notify_llm_payload, observation_hook_ctx,
    prepend_system_messages, refresh_available_tools, resolve_tool_route,
    should_retry_stalled_stream_round, stream_tools, tool_round_closes, user_context_for_route,
};
use crate::costing::apply_resolved_cost_usd;
use crate::events::{ProcessEvent, ProcessEventKind, StatusEmitter, emit_safe};
use crate::guardrails::{GuardrailError, GuardrailOutcome, GuardrailRegistry, GuardrailStage};
use crate::hooks::{HookRegistry, HookStage};
use crate::http::{
    HttpClient,
    sse::{HeartbeatAction, HeartbeatWatch, SseCallbackError, SseParser},
};
use crate::openai::ChatCompletionChunk;
use crate::openai::{
    ChatMessage, ContentPart, FunctionCall, ImageDetail, MessageContent, ToolCall,
};
use crate::proto;
use crate::tools::{
    ActiveToolSet, DEFAULT_TOOL_ROUTE_MODEL, ROUTER_TOOL_NAME, ToolMode, ToolRegistry, ToolSpec,
    is_router_call, router_query_from_calls,
};

impl From<ResponseError> for ChatError {
    fn from(e: ResponseError) -> Self {
        match e {
            ResponseError::Chat(c) => c,
            ResponseError::Http(h) => ChatError::Http(h),
            ResponseError::Serde(s) => ChatError::Serde(s),
            ResponseError::NoOutput => ChatError::NoChoice,
            ResponseError::MaxToolRounds(n) => ChatError::MaxToolRounds(n),
            ResponseError::Cancelled => ChatError::Cancelled,
            ResponseError::StreamFailed(msg) => ChatError::Api(msg),
        }
    }
}

/// Errors from the Responses API pipeline.
#[derive(Debug, Error)]
pub enum ResponseError {
    #[error(transparent)]
    Chat(ChatError),
    #[error(transparent)]
    Http(#[from] crate::http::Error),
    #[error(transparent)]
    Serde(#[from] serde_json::Error),
    #[error("response contained no output")]
    NoOutput,
    #[error("exceeded max tool rounds ({0})")]
    MaxToolRounds(u32),
    #[error("request cancelled")]
    Cancelled,
    #[error("response stream failed: {0}")]
    StreamFailed(String),
}

impl From<ChatError> for ResponseError {
    fn from(e: ChatError) -> ResponseError {
        match e {
            ChatError::Cancelled => ResponseError::Cancelled,
            other => ResponseError::Chat(other),
        }
    }
}

impl From<crate::hooks::HookError> for ResponseError {
    fn from(e: crate::hooks::HookError) -> Self {
        ResponseError::Chat(ChatError::Hook(e))
    }
}

fn fail_response_partial(
    cause: ResponseError,
    messages: &[ChatMessage],
    injected_prefix: usize,
) -> ResponseError {
    let chat = match cause {
        ResponseError::Chat(c) => c,
        ResponseError::Http(h) => ChatError::Http(h),
        ResponseError::Serde(s) => ChatError::Serde(s),
        ResponseError::NoOutput => ChatError::NoChoice,
        ResponseError::MaxToolRounds(n) => ChatError::MaxToolRounds(n),
        ResponseError::Cancelled => ChatError::Cancelled,
        ResponseError::StreamFailed(msg) => ChatError::Api(msg),
    };
    ResponseError::Chat(fail_partial(chat, messages, injected_prefix))
}

/// Completed Responses API turn.
#[derive(Debug, Clone)]
pub struct ResponseOutcome {
    pub id: String,
    pub content: Option<String>,
    pub rounds: u32,
    pub usage: Option<proto::Usage>,
    pub request_id: String,
    pub model_used: String,
    pub raw_output: Vec<ResponseOutputItem>,
    /// Caller-visible chat history after this turn (for audit/resume).
    pub messages: Vec<ChatMessage>,
}

/// Streaming Responses API outcome.
#[derive(Debug, Clone)]
pub struct ResponseStreamOutcome {
    pub id: String,
    pub content: String,
    pub usage: Option<proto::Usage>,
    pub request_id: String,
    pub model_used: String,
}

#[derive(Debug, Clone)]
pub enum ResponseInputItem {
    Message {
        role: String,
        content: Value,
    },
    FunctionCall {
        call_id: String,
        name: String,
        arguments: String,
    },
    FunctionCallOutput {
        call_id: String,
        output: String,
    },
    /// Exact provider object. Used for reasoning items so the cache prefix stays stable.
    Raw(Value),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum TaggedResponseInput {
    Message {
        role: String,
        #[serde(default)]
        content: Value,
    },
    FunctionCall {
        call_id: String,
        name: String,
        arguments: String,
    },
    FunctionCallOutput {
        call_id: String,
        output: String,
    },
}

impl From<TaggedResponseInput> for ResponseInputItem {
    fn from(item: TaggedResponseInput) -> Self {
        match item {
            TaggedResponseInput::Message { role, content } => Self::Message { role, content },
            TaggedResponseInput::FunctionCall {
                call_id,
                name,
                arguments,
            } => Self::FunctionCall {
                call_id,
                name,
                arguments,
            },
            TaggedResponseInput::FunctionCallOutput { call_id, output } => {
                Self::FunctionCallOutput { call_id, output }
            }
        }
    }
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum TaggedResponseInputRef<'a> {
    Message {
        role: &'a str,
        content: &'a Value,
    },
    FunctionCall {
        call_id: &'a str,
        name: &'a str,
        arguments: &'a str,
    },
    FunctionCallOutput {
        call_id: &'a str,
        output: &'a str,
    },
}

impl Serialize for ResponseInputItem {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match self {
            Self::Raw(value) => value.serialize(serializer),
            Self::Message { role, content } => {
                TaggedResponseInputRef::Message { role, content }.serialize(serializer)
            }
            Self::FunctionCall {
                call_id,
                name,
                arguments,
            } => TaggedResponseInputRef::FunctionCall {
                call_id,
                name,
                arguments,
            }
            .serialize(serializer),
            Self::FunctionCallOutput { call_id, output } => {
                TaggedResponseInputRef::FunctionCallOutput { call_id, output }.serialize(serializer)
            }
        }
    }
}

impl<'de> Deserialize<'de> for ResponseInputItem {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = Value::deserialize(deserializer)?;
        if value.get("type").and_then(Value::as_str) == Some("reasoning") {
            return Ok(Self::Raw(value));
        }
        let tagged: TaggedResponseInput =
            serde_json::from_value(value).map_err(serde::de::Error::custom)?;
        Ok(Self::from(tagged))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseOutputItem {
    Message {
        id: Option<String>,
        role: Option<String>,
        content: Option<Vec<OutputContentPart>>,
    },
    FunctionCall {
        /// Responses output item id (`fc_...`) when the API also sends `call_id`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(default)]
        call_id: String,
        name: String,
        arguments: String,
    },
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OutputContentPart {
    OutputText {
        text: String,
    },
    #[serde(other)]
    Unknown,
}

#[doc(hidden)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponseReasoning {
    pub effort: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

#[cfg(test)]
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ResponseCreateRequest {
    model: String,
    input: ResponseInput,
    #[serde(skip_serializing_if = "Option::is_none")]
    instructions: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<ResponseTool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    previous_response_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<crate::openai::ToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<ResponseReasoning>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_cache_key: Option<String>,
}

fn reasoning_from_options(options: &ChatOptions) -> Option<ResponseReasoning> {
    let effort = options.reasoning_effort.as_deref()?.trim();
    if effort.is_empty() {
        return None;
    }
    let normalized = crate::chat::reasoning::normalize_reasoning_effort_str(&options.model, effort)
        .or_else(|| {
            let is_none = crate::chat::reasoning::ReasoningEffort::parse(effort)
                == Some(crate::chat::reasoning::ReasoningEffort::None);
            (!is_none).then(|| effort.to_string())
        })?;
    Some(ResponseReasoning {
        effort: normalized,
        summary: options.reasoning_summary.api_value().map(str::to_string),
    })
}

fn response_cache_key(options: &ChatOptions) -> Option<String> {
    options.prompt_cache_key.clone()
}

/// Responses `instructions`, with the turn context when no user row carries it.
///
/// [`chat_messages_to_response_input`] drops every `system` row.
fn response_instructions(options: &ChatOptions, turn_context: &TurnContext) -> Option<String> {
    let stable = effective_system_prompt(options);
    match (stable, turn_context.fallback_block()) {
        (Some(stable), Some(block)) => Some(format!("{stable}\n\n{block}")),
        (None, Some(block)) => Some(block.to_string()),
        (stable, None) => stable,
    }
}

/// [`next_response_input`] from the request copy that carries the turn context.
///
/// A chained round omits the context because the provider retains the earlier items.
fn response_input_for(
    supports_chaining: bool,
    request_messages: &[ChatMessage],
    previous_response_id: &Option<String>,
    tool_input: &Option<Vec<ResponseInputItem>>,
) -> ResponseInput {
    if supports_chaining {
        next_response_input(request_messages, previous_response_id, tool_input)
    } else {
        chat_messages_to_response_input(request_messages)
    }
}

fn can_chain_tool_input(
    previous_response_id: &Option<String>,
    tool_input: &Option<Vec<ResponseInputItem>>,
) -> bool {
    previous_response_id
        .as_ref()
        .is_some_and(|id| !id.is_empty())
        && tool_input.as_ref().is_some_and(|items| !items.is_empty())
}

#[doc(hidden)]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ResponseInput {
    Text(String),
    Items(Vec<ResponseInputItem>),
}

#[doc(hidden)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponseTool {
    pub r#type: String,
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub parameters: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ResponseObject {
    #[serde(default)]
    id: String,
    #[serde(default)]
    output: Vec<ResponseOutputItem>,
    usage: Option<ResponseUsage>,
    #[serde(skip)]
    provider_blocks: Option<Vec<Value>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ResponseUsageDetails {
    #[serde(default)]
    cached_tokens: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ResponseUsage {
    input_tokens: Option<u32>,
    output_tokens: Option<u32>,
    total_tokens: Option<u32>,
    #[serde(default)]
    input_tokens_details: Option<ResponseUsageDetails>,
    #[serde(default, alias = "cost_usd", alias = "total_cost")]
    cost: Option<f64>,
}

fn tools_from_registry(specs: &[ToolSpec]) -> Vec<ResponseTool> {
    specs
        .iter()
        .map(|s| ResponseTool {
            r#type: "function".to_string(),
            name: s.name.clone(),
            description: s.description.clone(),
            parameters: s.parameters_schema.clone(),
        })
        .collect()
}

#[derive(Deserialize)]
struct FastResponsesDelta<'a> {
    #[serde(default, borrow)]
    r#type: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    delta: Option<Cow<'a, str>>,
}

fn begin_responses_llm<'a>(
    request_id: &'a str,
    model_ref: &'a crate::providers::ModelRef,
    messages: &'a [ChatMessage],
    tools: Option<&'a [ToolSpec]>,
    options: &'a ChatOptions,
) -> crate::telemetry::openinference::LlmSpan {
    let params = crate::telemetry::openinference::InvocationParams {
        temperature: options.temperature,
        top_p: options.top_p,
        max_completion_tokens: options.max_completion_tokens,
        reasoning_effort: options.reasoning_effort.as_deref(),
        seed: options.seed,
    };
    crate::telemetry::openinference::LlmSpan::begin_chat(
        &crate::telemetry::openinference::LlmStart {
            session_id: request_id,
            model_name: &model_ref.model,
            provider: model_ref.provider.as_str(),
            messages,
            tools,
            params: &params,
        },
    )
}

fn finish_responses_llm(
    llm: &crate::telemetry::openinference::LlmSpan,
    model_ref: &crate::providers::ModelRef,
    content: &str,
    calls: &[(String, String, String)],
    usage: Option<&proto::Usage>,
) {
    #[cfg(feature = "otlp")]
    {
        let tool_calls = if calls.is_empty() {
            None
        } else {
            Some(
                calls
                    .iter()
                    .map(|(id, name, arguments)| ToolCall {
                        id: id.clone(),
                        kind: "function".to_string(),
                        function: FunctionCall {
                            name: name.clone(),
                            arguments: arguments.clone(),
                        },
                    })
                    .collect(),
            )
        };
        let output = ChatMessage {
            role: "assistant".to_string(),
            content: if content.is_empty() {
                None
            } else {
                Some(MessageContent::Text(content.to_string()))
            },
            tool_calls,
            tool_call_id: None,
            name: None,
            refusal: None,
            provider_blocks: None,
        };
        llm.finish(&crate::telemetry::openinference::LlmFinish {
            model_name: &model_ref.model,
            provider: model_ref.provider.as_str(),
            finish_reason: None,
            usage,
            output: &output,
        });
    }
    #[cfg(not(feature = "otlp"))]
    {
        let _ = (llm, model_ref, content, calls, usage);
    }
}

fn finish_responses_round(
    llm: &crate::telemetry::openinference::LlmSpan,
    model_ref: &crate::providers::ModelRef,
    round_state: &ResponsesStreamRound,
) {
    #[cfg(feature = "otlp")]
    {
        let calls: Vec<(String, String, String)> = round_state
            .function_calls
            .iter()
            .map(|call| {
                (
                    call.call_id.clone(),
                    call.name.clone(),
                    call.arguments.clone(),
                )
            })
            .collect();
        finish_responses_llm(
            llm,
            model_ref,
            &round_state.content,
            &calls,
            round_state.usage.as_ref(),
        );
    }
    #[cfg(not(feature = "otlp"))]
    {
        let _ = (llm, model_ref, round_state);
    }
}

fn usage_from_response(u: &ResponseUsage) -> proto::Usage {
    proto::Usage {
        prompt_tokens: u.input_tokens.unwrap_or(0),
        completion_tokens: u.output_tokens.unwrap_or(0),
        total_tokens: u.total_tokens.unwrap_or(0),
        cached_tokens: u
            .input_tokens_details
            .as_ref()
            .and_then(|d| d.cached_tokens)
            .filter(|&n| n > 0),
        reasoning_tokens: None,
        cost_usd: crate::costing::sanitize_billed_cost_usd(u.cost),
    }
}

fn usage_from_response_json(u: &Value) -> proto::Usage {
    let cached = crate::usage::cached_tokens_from_usage_json(u);
    proto::Usage {
        prompt_tokens: u.get("input_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
        completion_tokens: u.get("output_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
        total_tokens: u.get("total_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
        cached_tokens: cached,
        reasoning_tokens: None,
        cost_usd: crate::costing::billed_cost_usd_from_usage_json(u),
    }
}

fn extract_output_text(output: &[ResponseOutputItem]) -> Option<String> {
    let mut parts = Vec::new();
    for item in output {
        if let ResponseOutputItem::Message {
            content: Some(content_parts),
            ..
        } = item
        {
            for part in content_parts {
                if let OutputContentPart::OutputText { text } = part {
                    parts.push(text.clone());
                }
            }
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(""))
    }
}

fn effective_function_call_id(call_id: &str, id: &Option<String>) -> String {
    if !call_id.is_empty() {
        call_id.to_string()
    } else {
        id.clone().unwrap_or_default()
    }
}

fn looks_like_function_call_id(id: &str) -> bool {
    id.starts_with("call_")
}

/// Prefer completed output when it has real `call_…` ids; otherwise keep streamed ids
/// (completed items sometimes only carry `fc_…` output item ids).
fn fill_missing_call_fields(target: &mut [StreamedFunctionCall], donor: &[StreamedFunctionCall]) {
    for call in target.iter_mut() {
        let Some(found) = donor.iter().find(|other| other.call_id == call.call_id) else {
            continue;
        };
        if call.name.is_empty() && !found.name.is_empty() {
            call.name = found.name.clone();
        }
        if call.arguments.trim().is_empty() && !found.arguments.trim().is_empty() {
            call.arguments = found.arguments.clone();
        }
    }
}

fn resolve_round_function_calls(round_state: &ResponsesStreamRound) -> Vec<StreamedFunctionCall> {
    let mut from_output = function_calls_from_output(&round_state.raw_output);
    if from_output.is_empty() {
        return round_state.function_calls.clone();
    }
    fill_missing_call_fields(&mut from_output, &round_state.function_calls);
    let output_has_call_ids = from_output
        .iter()
        .any(|c| looks_like_function_call_id(&c.call_id));
    if output_has_call_ids {
        return from_output;
    }
    let stream_has_call_ids = round_state
        .function_calls
        .iter()
        .any(|c| looks_like_function_call_id(&c.call_id));
    if stream_has_call_ids {
        let mut streamed = round_state.function_calls.clone();
        fill_missing_call_fields(&mut streamed, &from_output);
        return streamed;
    }
    from_output
}

/// `call_id` from a Responses SSE payload (`call_...`), not the output item id (`fc_...`).
fn explicit_call_id_from_value(v: &Value) -> Option<String> {
    v.get("call_id")
        .or_else(|| v.pointer("/item/call_id"))
        .and_then(|x| x.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn push_streamed_function_call(
    round_state: &mut ResponsesStreamRound,
    call: StreamedFunctionCall,
) -> bool {
    if let Some(existing) = round_state
        .function_calls
        .iter_mut()
        .find(|c| c.call_id == call.call_id)
    {
        if existing.name.is_empty() && !call.name.is_empty() {
            existing.name = call.name;
        }
        if existing.arguments.trim().is_empty() && !call.arguments.trim().is_empty() {
            existing.arguments = call.arguments;
        }
        return false;
    }
    round_state.function_calls.push(call);
    true
}

fn function_calls(output: &[ResponseOutputItem]) -> Vec<(String, String, String)> {
    output
        .iter()
        .filter_map(|item| {
            if let ResponseOutputItem::FunctionCall {
                id,
                call_id,
                name,
                arguments,
            } = item
            {
                let resolved = effective_function_call_id(call_id, id);
                Some((resolved, name.clone(), arguments.clone()))
            } else {
                None
            }
        })
        .collect()
}

fn initial_previous_response_id(options: &ChatOptions) -> Option<String> {
    options
        .extra_json
        .as_ref()
        .and_then(|extra| extra.get("previous_response_id"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

#[cfg(test)]
fn shape_responses_body(body: &mut Value, provider: &dyn crate::providers::LlmProvider) {
    if let Some(obj) = body.as_object_mut() {
        if !provider.supports_previous_response_id() {
            obj.remove("previous_response_id");
            obj.remove("store");
        }
        if !provider.supports_prompt_cache_key() {
            obj.remove("prompt_cache_key");
        }
    }
}

fn response_object_from_normalized(
    normalized: crate::providers::NormalizedResponse,
) -> Result<ResponseObject, ResponseError> {
    let output: Vec<ResponseOutputItem> = normalized
        .output
        .as_array()
        .map(|items| {
            items
                .iter()
                .filter_map(|item| serde_json::from_value(item.clone()).ok())
                .collect()
        })
        .unwrap_or_default();
    let usage = normalized.usage.map(|u| ResponseUsage {
        input_tokens: Some(u.prompt_tokens),
        output_tokens: Some(u.completion_tokens),
        total_tokens: Some(u.total_tokens),
        input_tokens_details: u.cached_tokens.map(|cached| ResponseUsageDetails {
            cached_tokens: Some(cached),
        }),
        cost: u.cost_usd,
    });
    Ok(ResponseObject {
        id: normalized.id,
        output,
        usage,
        provider_blocks: normalized.provider_blocks,
    })
}

struct ResponsesPostCall<'a> {
    http: &'a HttpClient,
    credentials: &'a crate::providers::ProviderCredentials,
    messages: &'a [ChatMessage],
    tool_specs: Option<&'a [ToolSpec]>,
    body: crate::providers::ProviderResponsesBody<'a>,
    options: &'a ChatOptions,
    request_id: &'a str,
    round: u32,
}

async fn provider_responses_post(
    call: ResponsesPostCall<'_>,
) -> Result<(ResponseObject, String), ResponseError> {
    let ResponsesPostCall {
        http,
        credentials,
        messages,
        tool_specs,
        body,
        options,
        request_id,
        round,
    } = call;
    use crate::chat::post_json_bytes_cancellable;
    use crate::fallback::{FallbackPolicy, effective_models};

    let models = effective_models(&options.model, options.model_fallback.as_ref());
    let default_policy = FallbackPolicy::default();
    let policy = options
        .model_fallback
        .as_ref()
        .map(|c| &c.policy)
        .unwrap_or(&default_policy);

    let mut last_err = None;
    for (i, model_str) in models.iter().enumerate() {
        if i > 0 {
            crate::fallback::emit_model_fallback(
                options.status_emitter.as_ref(),
                request_id,
                &models[i - 1],
                model_str,
                round,
            )
            .await;
        }

        let model_ref = crate::providers::parse_model_ref(model_str);
        credentials
            .key_for(model_ref.provider)
            .map_err(ChatError::Credentials)?;

        let provider = crate::chat::resolve_chat_provider(&model_ref, credentials)?;
        let body_copy = match &body {
            crate::providers::ProviderResponsesBody::Value(v) => {
                crate::providers::ProviderResponsesBody::Value(v)
            }
            crate::providers::ProviderResponsesBody::Structured(spec) => {
                crate::providers::ProviderResponsesBody::Structured(
                    crate::providers::ResponseRequestSpec {
                        input: spec.input,
                        instructions: spec.instructions,
                        tools: spec.tools,
                        previous_response_id: spec.previous_response_id,
                        tool_choice: spec.tool_choice,
                        reasoning: spec.reasoning,
                        prompt_cache_key: spec.prompt_cache_key,
                    },
                )
            }
        };
        let ctx = crate::providers::ProviderResponsesBytesContext {
            model_ref: &model_ref,
            credentials,
            body: body_copy,
            messages,
            tools: tool_specs,
            stream: false,
            options,
        };
        let req = provider.build_responses_request_bytes(&ctx);

        let header_refs: Vec<(&str, &str)> = req
            .headers
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let llm = begin_responses_llm(request_id, &model_ref, messages, tool_specs, options);

        match post_json_bytes_cancellable(
            http,
            &req.url,
            req.body,
            &header_refs,
            Some(req.rate_limit_key),
            options.cancel.as_ref(),
        )
        .await
        {
            Ok(val) => {
                let normalized = provider.parse_responses_response(&val).map_err(|e| {
                    llm.fail(&e.to_string());
                    ResponseError::Chat(ChatError::Http(crate::http::Error::InvalidJson(
                        e.to_string(),
                    )))
                })?;
                let resp = match response_object_from_normalized(normalized) {
                    Ok(resp) => resp,
                    Err(err) => {
                        llm.fail(&err.to_string());
                        return Err(err);
                    }
                };
                let text = extract_output_text(&resp.output).unwrap_or_default();
                let calls = function_calls(&resp.output);
                let usage = resp.usage.as_ref().map(usage_from_response);
                finish_responses_llm(&llm, &model_ref, &text, &calls, usage.as_ref());
                return Ok((resp, model_ref.raw));
            }
            Err(e) => {
                llm.fail(&e.to_string());
                if i + 1 < models.len()
                    && crate::fallback::chat_error_eligible_for_fallback(&e, policy)
                {
                    last_err = Some(e);
                    continue;
                }
                return Err(ResponseError::from(e));
            }
        }
    }
    Err(last_err
        .map(ResponseError::from)
        .unwrap_or(ResponseError::Chat(ChatError::Http(
            crate::http::Error::InvalidJson("model fallback exhausted".into()),
        ))))
}

async fn post_response(
    call: ResponsesPostCall<'_>,
) -> Result<(ResponseObject, String), ResponseError> {
    provider_responses_post(call).await
}

/// Non-streaming Responses API tool loop with `previous_response_id` threading.
#[instrument(
    skip(http, registry, hooks, guardrails, options, user_message),
    fields(model = %options.model)
)]
pub async fn complete_with_tools(
    http: &HttpClient,
    registry: &ToolRegistry,
    hooks: &HookRegistry,
    guardrails: &GuardrailRegistry,
    user_message: impl Into<String>,
    options: &ChatOptions,
) -> Result<ResponseOutcome, ResponseError> {
    let user_message = user_message.into();
    let mut messages: Vec<ChatMessage> = Vec::new();
    let _injected_prefix = prepend_system_messages(options, &mut messages);
    messages.push(ChatMessage::text("user", user_message.clone()));
    responses_tool_loop(
        http,
        registry,
        hooks,
        guardrails,
        messages,
        user_message,
        options,
    )
    .await
}

/// Continue a Responses tool loop from an existing transcript (audit resume).
#[instrument(
    skip(http, registry, hooks, guardrails, messages, options),
    fields(model = %options.model)
)]
pub async fn complete_from_messages(
    http: &HttpClient,
    registry: &ToolRegistry,
    hooks: &HookRegistry,
    guardrails: &GuardrailRegistry,
    messages: Vec<ChatMessage>,
    options: &ChatOptions,
) -> Result<ResponseOutcome, ResponseError> {
    let user_message = messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .and_then(|m| m.content.as_ref())
        .and_then(|c| c.as_text())
        .unwrap_or("")
        .to_string();
    responses_tool_loop(
        http,
        registry,
        hooks,
        guardrails,
        messages,
        user_message,
        options,
    )
    .await
}

async fn responses_tool_loop(
    http: &HttpClient,
    registry: &ToolRegistry,
    hooks: &HookRegistry,
    guardrails: &GuardrailRegistry,
    mut messages: Vec<ChatMessage>,
    user_message: String,
    options: &ChatOptions,
) -> Result<ResponseOutcome, ResponseError> {
    let start = Instant::now();
    let request_id = options
        .request_id
        .clone()
        .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
    crate::telemetry::openinference::tag_chain(&request_id);
    crate::telemetry::openinference::set_input_text(&user_message);

    let credentials = credentials_for(options);

    // Input guardrails on user message
    if !guardrails.input_is_empty().await {
        let (outcome, guard_name) = guardrails.run_input(&user_message).await;
        match outcome {
            GuardrailOutcome::Allow(_) => {}
            GuardrailOutcome::Block(reason) => {
                return Err(ResponseError::Chat(ChatError::Guardrail(
                    GuardrailError::new(GuardrailStage::Input, guard_name, reason),
                )));
            }
        }
    }

    let (mut all_specs, specs_rev) = registry.list_specs_with_revision().await;
    let mut active_set = ActiveToolSet::new(all_specs.clone(), options.tool_mode);
    active_set.registry_revision = Some(specs_rev);
    active_set.restore_routed_from_messages(&messages);
    let mut closing = false;
    let route_model = options
        .tool_route_model
        .as_deref()
        .unwrap_or(DEFAULT_TOOL_ROUTE_MODEL);

    let mut api_calls = 0u32;
    let mut model_used;
    let mut previous_response_id = initial_previous_response_id(options);
    let mut tool_input: Option<Vec<ResponseInputItem>> = None;
    let loop_guard = new_tool_loop_guard();
    let injected_prefix = injected_system_prefix_count(options);
    let turn_context = TurnContext::new(options, &messages);
    let mut last_prefix_hash = None;
    crate::chat::transition::emit_start(
        options.transition_log.as_ref(),
        &request_id,
        &conversation_messages_for_client(&messages, injected_prefix, 0),
    )
    .await;

    let outcome = loop {
        if api_calls >= options.max_tool_rounds {
            if options.answer_after_tool_cap && !closing && api_calls > 0 {
                closing = true;
            } else {
                return Err(ResponseError::MaxToolRounds(options.max_tool_rounds));
            }
        }
        api_calls += 1;
        if let Some(logger) = &options.context_event_logger {
            logger.log(format!(
                "context responses_round={} user_chars={} tool_items={}",
                api_calls,
                user_message.chars().count(),
                tool_input.as_ref().map_or(0, Vec::len),
            ));
        }

        if !hooks.is_empty_for(&HookStage::PreCompletion).await {
            hooks
                .run(
                    HookStage::PreCompletion,
                    observation_hook_ctx(
                        HookStage::PreCompletion,
                        user_message.clone(),
                        &request_id,
                        api_calls,
                        &options.model,
                    ),
                )
                .await?;
        }

        if options.status_emitter.is_some() {
            emit_safe(options.status_emitter.as_ref(), {
                let mut ev =
                    ProcessEvent::new(ProcessEventKind::LlmCallStart, &request_id, &options.model);
                ev.round = api_calls;
                ev
            })
            .await;
        }

        refresh_available_tools(registry, &mut all_specs, &mut active_set, options.tool_mode).await;
        let active_specs = if closing {
            None
        } else {
            active_set.specs_for_llm()
        };
        let tools_owned = active_specs.map(tools_from_registry);
        let request_messages = turn_context.apply(&messages);
        log_prefix_guard(options, active_specs, &mut last_prefix_hash);
        notify_llm_payload(options, api_calls, &request_id, &request_messages);

        let provider = crate::chat::resolve_chat_provider(
            &crate::providers::parse_model_ref(&options.model),
            &credentials,
        )?;
        let input = response_input_for(
            provider.supports_previous_response_id(),
            &request_messages,
            &previous_response_id,
            &tool_input,
        );

        let instructions = response_instructions(options, &turn_context);
        let reasoning = reasoning_from_options(options);
        let cache_key = response_cache_key(options);
        let body = crate::providers::ProviderResponsesBody::Structured(
            crate::providers::ResponseRequestSpec {
                input: &input,
                instructions: instructions.as_deref(),
                tools: tools_owned.as_deref(),
                previous_response_id: previous_response_id.as_deref(),
                tool_choice: options.tool_choice.as_ref(),
                reasoning: reasoning.as_ref(),
                prompt_cache_key: cache_key.as_deref(),
            },
        );

        let (resp, round_model) = post_response(ResponsesPostCall {
            http,
            credentials: &credentials,
            messages: &request_messages,
            tool_specs: active_specs,
            body,
            options,
            request_id: &request_id,
            round: api_calls,
        })
        .await?;

        model_used = round_model;
        previous_response_id = Some(resp.id.clone());

        let mut usage_proto = resp.usage.as_ref().map(usage_from_response);
        let estimated_cost = usage_proto
            .as_mut()
            .map(|u| apply_resolved_cost_usd(&model_used, u, u.cost_usd));

        let calls = function_calls(&resp.output);
        let tool_call_count = calls.len() as u32;
        emit_safe(options.status_emitter.as_ref(), {
            let mut ev = ProcessEvent::new(ProcessEventKind::LlmCallEnd, &request_id, &model_used);
            ev.round = api_calls;
            ev.tool_call_count = tool_call_count;
            ev.usage = usage_proto;
            ev.estimated_cost_usd = estimated_cost;
            ev
        })
        .await;

        if !closing && !calls.is_empty() {
            let tool_calls: Vec<ToolCall> = calls
                .iter()
                .map(|(call_id, name, args)| ToolCall {
                    id: call_id.clone(),
                    kind: "function".to_string(),
                    function: FunctionCall {
                        name: name.clone(),
                        arguments: args.clone(),
                    },
                })
                .collect();
            if active_set.has_router() && is_router_call(&tool_calls) {
                let round_start = messages.len();
                let outputs = handle_responses_router_round(ResponsesRouterRound {
                    http,
                    credentials: &credentials,
                    messages: &mut messages,
                    active_set: &mut active_set,
                    tool_calls: &tool_calls,
                    provider_blocks: resp.provider_blocks.clone(),
                    assistant_text: None,
                    route_model,
                    options,
                    request_id: &request_id,
                    round: api_calls,
                    previous_response_id: &mut previous_response_id,
                    tool_input: &mut tool_input,
                })
                .await;
                if let Some(outputs) = outputs {
                    crate::chat::transition::emit_messages(
                        options.transition_log.as_ref(),
                        &request_id,
                        &messages[round_start..],
                    )
                    .await;
                    if previous_response_id
                        .as_ref()
                        .is_some_and(|id| !id.is_empty())
                    {
                        tool_input = Some(outputs);
                    }
                }
                continue;
            }
            let code_allowlist = (active_set.mode() == ToolMode::Code && active_set.routed)
                .then(|| Arc::new(active_set.code_allowlist()));
            let ctx = DispatchCtx {
                hooks,
                registry,
                status_emitter: options.status_emitter.as_ref(),
                request_id: &request_id,
                round: api_calls,
                model: &model_used,
                emit_start: true,
                tool_result_max_chars: options.tool_result_max_chars,
                loop_guard: Some(&loop_guard),
                cancel: options.cancel.as_ref(),
                code_allowlist,
                code_limits: options.code_limits.clone(),
            };
            let results = futures_util::future::join_all(
                tool_calls.iter().map(|tc| dispatch_one(tc, ctx.clone())),
            )
            .await;

            let mut outputs = Vec::new();
            let round_start = messages.len();
            messages.push(ChatMessage {
                role: "assistant".to_string(),
                content: None,
                tool_calls: Some(tool_calls.clone()),
                tool_call_id: None,
                name: None,
                refusal: None,
                provider_blocks: resp.provider_blocks.clone(),
            });
            for (r, (call_id, _, _)) in results.into_iter().zip(calls.iter()) {
                let msg = r?;
                let out_text = msg
                    .content
                    .as_ref()
                    .and_then(|c| c.as_text())
                    .unwrap_or("{}");
                outputs.push(ResponseInputItem::FunctionCallOutput {
                    call_id: call_id.clone(),
                    output: out_text.to_string(),
                });
                messages.push(msg);
            }
            if tool_round_closes(&messages) {
                closing = true;
            }
            let mut vision_attached = false;
            if let Some(store) = &options.image_store {
                let store = store.lock().await;
                vision_attached =
                    crate::images::attach_vision_from_tool_results(&mut messages, &store) > 0;
            }
            crate::chat::transition::emit_messages(
                options.transition_log.as_ref(),
                &request_id,
                &messages[round_start..],
            )
            .await;
            if vision_attached {
                reset_chain_after_context_mutation(&mut previous_response_id, &mut tool_input);
                continue;
            }
            tool_input = Some(outputs);
            continue;
        }

        let content = extract_output_text(&resp.output);

        messages.push(ChatMessage {
            role: "assistant".to_string(),
            content: content.clone().map(MessageContent::Text),
            tool_calls: None,
            tool_call_id: None,
            name: None,
            refusal: None,
            provider_blocks: resp.provider_blocks.clone(),
        });

        if !guardrails.output_is_empty().await {
            let text = content.clone().unwrap_or_default();
            let (guard_out, guard_name) = guardrails.run_output(&text).await;
            match guard_out {
                GuardrailOutcome::Allow(transformed) => {
                    if let Some(last) = messages.iter_mut().rev().find(|m| m.role == "assistant") {
                        last.content = Some(MessageContent::Text(transformed.clone()));
                    }
                    break ResponseOutcome {
                        id: resp.id,
                        content: Some(transformed),
                        rounds: api_calls,
                        usage: usage_proto,
                        request_id: request_id.clone(),
                        model_used: model_used.clone(),
                        raw_output: resp.output,
                        messages: into_conversation_messages_for_client(
                            messages,
                            injected_prefix,
                            0,
                        ),
                    };
                }
                GuardrailOutcome::Block(reason) => {
                    return Err(ResponseError::Chat(ChatError::Guardrail(
                        GuardrailError::new(GuardrailStage::Output, guard_name, reason),
                    )));
                }
            }
        }

        break ResponseOutcome {
            id: resp.id,
            content,
            rounds: api_calls,
            usage: usage_proto,
            request_id: request_id.clone(),
            model_used: model_used.clone(),
            raw_output: resp.output,
            messages: into_conversation_messages_for_client(messages, injected_prefix, 0),
        };
    };

    tracing::info!(
        request_id = %outcome.request_id,
        model = %outcome.model_used,
        rounds = outcome.rounds,
        elapsed_ms = start.elapsed().as_secs_f64() * 1000.0,
        "responses complete_with_tools finished"
    );
    crate::telemetry::openinference::set_output_text(outcome.content.as_deref().unwrap_or(""));

    Ok(outcome)
}

/// Stream Responses API output; `on_delta` receives text token deltas.
#[instrument(
    skip(http, _hooks, guardrails, options, on_delta, user_message),
    fields(model = %options.model)
)]
pub async fn stream_response<F>(
    http: &HttpClient,
    _hooks: &HookRegistry,
    guardrails: &GuardrailRegistry,
    user_message: impl Into<String>,
    options: &ChatOptions,
    mut on_delta: F,
) -> Result<ResponseStreamOutcome, ResponseError>
where
    F: FnMut(String) + Send,
{
    let user_message = user_message.into();
    let request_id = options
        .request_id
        .clone()
        .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
    crate::telemetry::openinference::tag_chain(&request_id);
    crate::telemetry::openinference::set_input_text(&user_message);

    if !guardrails.input_is_empty().await {
        let (outcome, guard_name) = guardrails.run_input(&user_message).await;
        if let GuardrailOutcome::Block(reason) = outcome {
            return Err(ResponseError::Chat(ChatError::Guardrail(
                GuardrailError::new(GuardrailStage::Input, guard_name, reason),
            )));
        }
    }

    let credentials = credentials_for(options);
    let mut messages = vec![ChatMessage::text("user", user_message.clone())];
    let _injected_prefix = prepend_system_messages(options, &mut messages);

    let request_messages = TurnContext::new(options, &messages).apply(&messages);
    let input = match &request_messages {
        std::borrow::Cow::Borrowed(_) => ResponseInput::Text(user_message),
        std::borrow::Cow::Owned(copy) => ResponseInput::Text(
            copy.iter()
                .find(|message| message.role == "user")
                .and_then(|message| message.content.as_ref()?.as_text())
                .map_or(user_message, str::to_string),
        ),
    };
    let instructions = effective_system_prompt(options);
    let reasoning = reasoning_from_options(options);
    let cache_key = response_cache_key(options);
    let body = crate::providers::ProviderResponsesBody::Structured(
        crate::providers::ResponseRequestSpec {
            input: &input,
            instructions: instructions.as_deref(),
            tools: None,
            previous_response_id: None,
            tool_choice: options.tool_choice.as_ref(),
            reasoning: reasoning.as_ref(),
            prompt_cache_key: cache_key.as_deref(),
        },
    );

    let mut ignore_reasoning = |_reasoning: String| {};
    let StreamedRound::Complete(round_state, model_used) = stream_one_response_round(
        ResponsesPostCall {
            http,
            credentials: &credentials,
            messages: &request_messages,
            tool_specs: None,
            body,
            options,
            request_id: &request_id,
            round: 1,
        },
        u32::MAX,
        &mut StreamCallbacks::new(&mut on_delta, &mut ignore_reasoning),
    )
    .await?
    else {
        return Err(ResponseError::StreamFailed(
            "stream stalled before first token".into(),
        ));
    };

    let mut content = round_state.content;
    if !guardrails.output_is_empty().await {
        let (outcome, guard_name) = guardrails.run_output(&content).await;
        match outcome {
            GuardrailOutcome::Allow(transformed) => content = transformed,
            GuardrailOutcome::Block(reason) => {
                return Err(ResponseError::Chat(ChatError::Guardrail(
                    GuardrailError::new(GuardrailStage::Output, guard_name, reason),
                )));
            }
        }
    }

    crate::telemetry::openinference::set_output_text(&content);
    Ok(ResponseStreamOutcome {
        id: round_state.response_id,
        content,
        usage: round_state.usage,
        request_id,
        model_used,
    })
}

/// Map chat history (excluding system messages) to Responses API input items.
///
/// Drops orphan `tool` / `function_call_output` items whose `call_id` is not present
/// on a preceding assistant `function_call` — the API rejects those with
/// `No tool call found for function call output`.
#[must_use]
pub(crate) fn chat_messages_to_response_input(messages: &[ChatMessage]) -> ResponseInput {
    let mut items = Vec::new();
    let mut known_call_ids = std::collections::HashSet::new();
    for msg in messages {
        if msg.role == "system" {
            continue;
        }
        if msg.role == "tool" {
            if let Some(call_id) = &msg.tool_call_id {
                if !known_call_ids.contains(call_id) {
                    tracing::warn!(
                        call_id,
                        "responses: dropping orphan tool result (no matching function_call)"
                    );
                    continue;
                }
                let output = msg
                    .content
                    .as_ref()
                    .map(MessageContent::text_for_summary)
                    .unwrap_or_default();
                items.push(ResponseInputItem::FunctionCallOutput {
                    call_id: call_id.clone(),
                    output,
                });
            }
            continue;
        }
        if msg.role == "assistant" {
            if let Some(blocks) = &msg.provider_blocks {
                for item in crate::openai::responses_reasoning_items(blocks) {
                    items.push(ResponseInputItem::Raw(item));
                }
            }
            if let Some(content) = msg
                .content
                .as_ref()
                .and_then(message_content_to_response_value)
            {
                items.push(ResponseInputItem::Message {
                    role: "assistant".into(),
                    content,
                });
            }
            if let Some(tool_calls) = &msg.tool_calls {
                for tc in tool_calls {
                    if tc.kind == "function" {
                        known_call_ids.insert(tc.id.clone());
                        items.push(ResponseInputItem::FunctionCall {
                            call_id: tc.id.clone(),
                            name: tc.function.name.clone(),
                            arguments: tc.function.arguments.clone(),
                        });
                    }
                }
            }
            continue;
        }
        if let Some(content) = msg
            .content
            .as_ref()
            .and_then(message_content_to_response_value)
        {
            items.push(ResponseInputItem::Message {
                role: msg.role.clone(),
                content,
            });
        }
    }
    ResponseInput::Items(items)
}

fn message_content_to_response_value(content: &MessageContent) -> Option<Value> {
    match content {
        MessageContent::Text(text) if !text.is_empty() => Some(Value::String(text.clone())),
        MessageContent::Text(_) => None,
        MessageContent::Parts(parts) => {
            let blocks = content_parts_to_response_parts(parts);
            if blocks.is_empty() {
                None
            } else if blocks.len() == 1
                && blocks[0].get("type").and_then(Value::as_str) == Some("input_text")
                && let Some(text) = blocks[0].get("text").and_then(Value::as_str)
            {
                Some(Value::String(text.to_string()))
            } else {
                Some(Value::Array(blocks))
            }
        }
    }
}

fn content_parts_to_response_parts(parts: &[ContentPart]) -> Vec<Value> {
    let mut out = Vec::new();
    for part in parts {
        match part {
            ContentPart::Text { text } if !text.is_empty() => {
                out.push(json!({"type": "input_text", "text": text}));
            }
            ContentPart::ImageUrl { image_url } => {
                let mut block = json!({
                    "type": "input_image",
                    "image_url": image_url.url,
                });
                if let Some(detail) = &image_url.detail {
                    block["detail"] = json!(image_detail_to_api(detail));
                }
                out.push(block);
            }
            ContentPart::ImageRef { hash, filename } => {
                let label = filename.as_deref().unwrap_or(hash.as_str());
                out.push(json!({
                    "type": "input_text",
                    "text": format!("[missing image: {label}]"),
                }));
            }
            ContentPart::File { file } => {
                if let Some(data) = &file.file_data {
                    let mut block = json!({
                        "type": "input_file",
                        "file_data": data,
                    });
                    if let Some(name) = &file.filename {
                        block["filename"] = json!(name);
                    }
                    out.push(block);
                }
            }
            ContentPart::InputAudio { .. } => {}
            ContentPart::Text { .. } => {}
        }
    }
    out
}

fn image_detail_to_api(detail: &ImageDetail) -> &'static str {
    match detail {
        ImageDetail::Auto => "auto",
        ImageDetail::Low => "low",
        ImageDetail::High => "high",
    }
}

/// Build the next Responses `input`: chain tool outputs only when `previous_response_id`
/// is usable; otherwise send full sanitized history.
fn next_response_input(
    messages: &[ChatMessage],
    previous_response_id: &Option<String>,
    tool_input: &Option<Vec<ResponseInputItem>>,
) -> ResponseInput {
    if can_chain_tool_input(previous_response_id, tool_input) {
        return ResponseInput::Items(tool_input.clone().unwrap_or_default());
    }
    if tool_input.is_some() {
        tracing::warn!(
            "responses: refusing tool-output chaining without previous_response_id; using full history"
        );
    }
    chat_messages_to_response_input(messages)
}

#[derive(Debug, Clone)]
struct StreamedFunctionCall {
    call_id: String,
    name: String,
    arguments: String,
}

#[derive(Debug, Default)]
struct ResponsesStreamRound {
    reasoning: String,
    content: String,
    function_calls: Vec<StreamedFunctionCall>,
    response_id: String,
    usage: Option<proto::Usage>,
    raw_output: Vec<ResponseOutputItem>,
    stream_error: Option<String>,
    chat_tool_dispatch: stream_tools::StreamingToolDispatch,
    chat_finish_reason: Option<String>,
    provider_blocks: Option<Vec<Value>>,
    reasoning_trace: crate::openai::ReasoningTrace,
    /// Set once a terminal SSE event arrives so the reader stops instead of
    /// waiting for the provider to close the connection.
    terminal: bool,
}

enum StreamedRound {
    Complete(Box<ResponsesStreamRound>, String),
    StallBeforeFirstToken,
}

fn responses_round_tools_started(state: &ResponsesStreamRound) -> bool {
    !state.function_calls.is_empty() || !state.chat_tool_dispatch.finish_remaining().is_empty()
}

fn should_retry_responses_stalled_round(
    err: &ChatError,
    stall_retries: u32,
    state: &ResponsesStreamRound,
) -> bool {
    state.reasoning.is_empty()
        && should_retry_stalled_stream_round(
            err,
            stall_retries,
            &state.content,
            responses_round_tools_started(state),
        )
}

fn heartbeat_timeout() -> crate::http::Error {
    tracing::warn!("LLM stream heartbeats carried no model tokens");
    crate::http::Error::StreamTimeout {
        phase: crate::http::StreamTimeoutPhase::Idle,
    }
}

fn http_stream_fail(
    err: crate::http::Error,
    stall_retries: u32,
    state: &ResponsesStreamRound,
) -> Result<StreamedRound, ResponseError> {
    let chat_err = ChatError::Http(err);
    if should_retry_responses_stalled_round(&chat_err, stall_retries, state) {
        Ok(StreamedRound::StallBeforeFirstToken)
    } else if let ChatError::Http(http_err) = chat_err {
        Err(ResponseError::Http(http_err))
    } else {
        Err(ResponseError::Chat(chat_err))
    }
}

fn format_sse_error_object(err: &Value) -> Option<String> {
    let code = err
        .get("code")
        .or_else(|| err.get("type"))
        .and_then(|c| c.as_str())
        .filter(|c| !c.is_empty());
    let message = err
        .get("message")
        .and_then(|m| m.as_str())
        .filter(|m| !m.is_empty());
    match (code, message) {
        (Some(c), Some(m)) => Some(format!("{c}: {m}")),
        (Some(c), None) => Some(c.to_string()),
        (None, Some(m)) => Some(m.to_string()),
        _ => None,
    }
}

fn extract_sse_error_message(v: &Value) -> Option<String> {
    if let Some(err) = v
        .pointer("/response/error")
        .and_then(format_sse_error_object)
    {
        return Some(err);
    }
    if let Some(err) = v.get("error").and_then(format_sse_error_object) {
        return Some(err);
    }
    v.get("message")
        .and_then(|m| m.as_str())
        .filter(|m| !m.is_empty())
        .map(str::to_string)
}

fn extract_stream_delta(v: &Value) -> Option<String> {
    v.get("delta")
        .and_then(|d| d.as_str())
        .map(str::to_string)
        .or_else(|| {
            v.pointer("/delta/text")
                .and_then(|t| t.as_str())
                .map(str::to_string)
        })
        .or_else(|| v.get("text").and_then(|t| t.as_str()).map(str::to_string))
        .or_else(|| {
            v.pointer("/part/text")
                .and_then(|t| t.as_str())
                .map(str::to_string)
        })
}

fn extract_reasoning_summaries_from_output(output: &Value) -> Option<String> {
    let arr = output.as_array()?;
    let mut parts = Vec::new();
    for item in arr {
        if item.get("type").and_then(|t| t.as_str()) != Some("reasoning") {
            continue;
        }
        if let Some(summary) = item.get("summary").and_then(|s| s.as_array()) {
            for part in summary {
                if let Some(text) = part.get("text").and_then(|t| t.as_str())
                    && !text.is_empty()
                {
                    parts.push(text.to_string());
                }
            }
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n"))
    }
}

fn function_calls_from_output(output: &[ResponseOutputItem]) -> Vec<StreamedFunctionCall> {
    output
        .iter()
        .filter_map(|item| {
            if let ResponseOutputItem::FunctionCall {
                id,
                call_id,
                name,
                arguments,
            } = item
            {
                Some(StreamedFunctionCall {
                    call_id: effective_function_call_id(call_id, id),
                    name: name.clone(),
                    arguments: arguments.clone(),
                })
            } else {
                None
            }
        })
        .collect()
}

fn resolve_sse_event_type(sse_event: Option<&str>, v: &Value) -> String {
    if let Some(t) = v
        .get("type")
        .and_then(|t| t.as_str())
        .filter(|t| !t.is_empty())
    {
        return t.to_string();
    }
    sse_event
        .filter(|e| !e.is_empty())
        .unwrap_or_default()
        .to_string()
}

fn deliver_output_text_if_needed(
    round_state: &mut ResponsesStreamRound,
    on_delta: &mut impl FnMut(String),
    text: String,
) {
    if text.is_empty() {
        return;
    }
    let was_empty = round_state.content.is_empty();
    round_state.content = text.clone();
    if was_empty {
        on_delta(text);
    }
}

fn parse_response_output_items(output: &Value) -> Vec<ResponseOutputItem> {
    let Some(arr) = output.as_array() else {
        return Vec::new();
    };
    if arr.is_empty() {
        return Vec::new();
    }
    if let Ok(parsed) = serde_json::from_value::<Vec<ResponseOutputItem>>(Value::Array(arr.clone()))
    {
        return parsed;
    }
    tracing::debug!("responses: batch output parse failed, falling back per-item");
    arr.iter()
        .filter_map(|item| serde_json::from_value::<ResponseOutputItem>(item.clone()).ok())
        .collect()
}

fn ingest_stream_output_item(
    parsed: ResponseOutputItem,
    round_state: &mut ResponsesStreamRound,
    on_delta: &mut impl FnMut(String),
) {
    round_state.raw_output.push(parsed.clone());
    match parsed {
        ResponseOutputItem::FunctionCall {
            id,
            call_id,
            name,
            arguments,
        } if !name.is_empty() => {
            let resolved_call_id = effective_function_call_id(&call_id, &id);
            let call = StreamedFunctionCall {
                call_id: resolved_call_id,
                name,
                arguments,
            };
            // Do not emit ToolCallStart here — the stream may still be open for
            // seconds after args complete. dispatch_one emits start when the tool
            // actually runs so the UI does not show a stuck "running" row.
            let _ = push_streamed_function_call(round_state, call);
        }
        item => {
            if round_state.content.is_empty()
                && let Some(text) = extract_output_text(&[item])
            {
                round_state.content = text.clone();
                on_delta(text);
            }
        }
    }
}

fn merge_chat_tool_dispatch(round_state: &mut ResponsesStreamRound) {
    if round_state.function_calls.is_empty() {
        for tc in round_state.chat_tool_dispatch.finish_remaining() {
            if tc.function.name.is_empty() {
                continue;
            }
            round_state.function_calls.push(StreamedFunctionCall {
                call_id: tc.id,
                name: tc.function.name,
                arguments: tc.function.arguments,
            });
        }
    }
}

fn apply_chat_completion_chunk_event(
    chunk: &ChatCompletionChunk,
    round_state: &mut ResponsesStreamRound,
    on_delta: &mut impl FnMut(String),
    on_reasoning_delta: &mut impl FnMut(String),
) -> bool {
    if chunk.choices.is_empty() && chunk.usage.is_none() {
        return false;
    }
    if !chunk.id.is_empty() {
        round_state.response_id = chunk.id.clone();
    }
    for choice in &chunk.choices {
        round_state.reasoning_trace.observe_delta(&choice.delta);
        if let Some(text) = choice.delta.reasoning_text() {
            round_state.reasoning.push_str(&text);
            on_reasoning_delta(text);
        }
    }
    let prev_len = round_state.content.len();
    let _ready = stream_tools::apply_openai_chunk(
        chunk,
        &mut round_state.content,
        &mut round_state.chat_tool_dispatch,
        &mut round_state.chat_finish_reason,
        &mut round_state.usage,
    );
    if round_state.content.len() > prev_len {
        on_delta(round_state.content[prev_len..].to_string());
    }
    true
}

fn try_apply_fast_responses_delta(
    event_name: Option<&str>,
    data: &str,
    round_state: &mut ResponsesStreamRound,
    on_delta: &mut impl FnMut(String),
    on_reasoning_delta: &mut impl FnMut(String),
    pending_reasoning: Option<&mut Vec<String>>,
) -> bool {
    let candidate = match event_name {
        Some(
            "response.output_text.delta"
            | "response.reasoning_text.delta"
            | "response.reasoning_summary_text.delta",
        ) => true,
        None => {
            data.contains("response.output_text.delta")
                || data.contains("response.reasoning_text.delta")
                || data.contains("response.reasoning_summary_text.delta")
        }
        Some(_) => false,
    };
    if !candidate {
        return false;
    }
    let Ok(parsed) = serde_json::from_str::<FastResponsesDelta<'_>>(data) else {
        return false;
    };
    let Some(delta) = parsed.delta else {
        return false;
    };
    let resolved_type = parsed
        .r#type
        .as_deref()
        .filter(|t| !t.is_empty())
        .or(event_name.filter(|e| !e.is_empty()));
    match resolved_type {
        Some("response.output_text.delta") => {
            let owned = delta.into_owned();
            round_state.content.push_str(&owned);
            on_delta(owned);
            true
        }
        Some("response.reasoning_text.delta" | "response.reasoning_summary_text.delta") => {
            let owned = delta.into_owned();
            round_state.reasoning.push_str(&owned);
            on_reasoning_delta(owned.clone());
            if let Some(pending) = pending_reasoning {
                pending.push(owned);
            }
            true
        }
        _ => false,
    }
}

fn apply_responses_stream_event_sync(
    v: &Value,
    event_type: &str,
    round_state: &mut ResponsesStreamRound,
    on_delta: &mut impl FnMut(String),
    on_reasoning_delta: &mut impl FnMut(String),
    pending_reasoning: Option<&mut Vec<String>>,
) {
    match event_type {
        "response.created" | "response.in_progress" => {
            if let Some(id) = v
                .pointer("/response/id")
                .or_else(|| v.get("id"))
                .and_then(|id| id.as_str())
            {
                round_state.response_id = id.to_string();
            }
        }
        "response.reasoning_text.delta" | "response.reasoning_summary_text.delta" => {
            if let Some(delta) = extract_stream_delta(v) {
                round_state.reasoning.push_str(&delta);
                on_reasoning_delta(delta.clone());
                if let Some(pending) = pending_reasoning {
                    pending.push(delta);
                }
            }
        }
        "response.output_text.delta" => {
            if let Some(delta) = extract_stream_delta(v) {
                round_state.content.push_str(&delta);
                on_delta(delta);
            }
        }
        "response.output_text.done" => {
            if let Some(text) = v.get("text").and_then(|t| t.as_str()) {
                deliver_output_text_if_needed(round_state, on_delta, text.to_string());
            }
        }
        "response.content_part.done" => {
            let part_type = v
                .pointer("/part/type")
                .and_then(|t| t.as_str())
                .unwrap_or_default();
            if part_type == "output_text"
                && let Some(text) = v.pointer("/part/text").and_then(|t| t.as_str())
            {
                deliver_output_text_if_needed(round_state, on_delta, text.to_string());
            }
        }
        "response.function_call_arguments.done" => {
            // Only trust explicit `call_id` here. `item_id` / `id` are `fc_...` output item ids
            // and must not be sent back as `function_call_output.call_id`.
            if let Some(call_id) = explicit_call_id_from_value(v) {
                let name = v
                    .get("name")
                    .or_else(|| v.pointer("/item/name"))
                    .and_then(|x| x.as_str())
                    .unwrap_or_default()
                    .to_string();
                let arguments = v
                    .get("arguments")
                    .or_else(|| v.pointer("/item/arguments"))
                    .and_then(|x| x.as_str())
                    .unwrap_or_default()
                    .to_string();
                if !name.is_empty() || !arguments.trim().is_empty() {
                    let call = StreamedFunctionCall {
                        call_id,
                        name,
                        arguments,
                    };
                    // Record the call only; ToolCallStart waits for dispatch_one.
                    // A later item can fill a missing name or the argument JSON.
                    let _ = push_streamed_function_call(round_state, call);
                }
            }
        }
        "response.output_item.done" => {
            if let Some(item) = v.get("item") {
                if let Ok(parsed) = serde_json::from_value::<ResponseOutputItem>(item.clone()) {
                    ingest_stream_output_item(parsed, round_state, on_delta);
                } else {
                    tracing::debug!("responses: failed to parse output_item.done item");
                }
            }
        }
        "response.completed" | "response.incomplete" => {
            round_state.terminal = true;
            if let Some(u) = v.pointer("/response/usage") {
                round_state.usage = Some(usage_from_response_json(u));
            }
            if let Some(id) = v.pointer("/response/id").and_then(|id| id.as_str()) {
                round_state.response_id = id.to_string();
            }
            if let Some(output) = v.pointer("/response/output") {
                if let Some(items) = crate::openai::reasoning_items_from_output(output) {
                    round_state.provider_blocks = Some(items);
                }
                let parsed = parse_response_output_items(output);
                if !parsed.is_empty() {
                    round_state.raw_output = parsed;
                } else if output.as_array().is_some_and(|a| !a.is_empty()) {
                    tracing::debug!(
                        "responses: response.completed output present but no items parsed"
                    );
                }
                if round_state.reasoning.is_empty()
                    && let Some(text) = extract_reasoning_summaries_from_output(output)
                {
                    round_state.reasoning = text.clone();
                    on_reasoning_delta(text.clone());
                    if let Some(pending) = pending_reasoning {
                        pending.push(text);
                    }
                }
                if round_state.content.is_empty()
                    && let Some(text) = extract_output_text(&round_state.raw_output)
                {
                    round_state.content = text.clone();
                    on_delta(text);
                }
            }
        }
        "error" | "response.error" | "response.failed" => {
            round_state.terminal = true;
            if let Some(id) = v.pointer("/response/id").and_then(|id| id.as_str()) {
                round_state.response_id = id.to_string();
            }
            if let Some(msg) = extract_sse_error_message(v) {
                tracing::warn!(event_type, error = %msg, "responses: stream error event");
                round_state.stream_error = Some(msg);
            } else {
                tracing::warn!(
                    event_type,
                    "responses: stream error event without parseable message"
                );
                round_state.stream_error = Some(format!("{event_type} (no details)"));
            }
        }
        other => {
            tracing::debug!(event_type = other, "responses: unhandled SSE event");
        }
    }
}

#[cfg(test)]
struct ApplyResponsesStreamEvent<'a, FO, FR> {
    v: &'a Value,
    event_type: &'a str,
    round_state: &'a mut ResponsesStreamRound,
    on_delta: &'a mut FO,
    on_reasoning_delta: &'a mut FR,
    status_emitter: Option<&'a Arc<StatusEmitter>>,
    request_id: &'a str,
    round: u32,
    model: &'a str,
}

#[cfg(test)]
async fn apply_responses_stream_event<FO, FR>(args: ApplyResponsesStreamEvent<'_, FO, FR>)
where
    FO: FnMut(String),
    FR: FnMut(String),
{
    let ApplyResponsesStreamEvent {
        v,
        event_type,
        round_state,
        on_delta,
        on_reasoning_delta,
        status_emitter,
        request_id,
        round,
        model,
    } = args;
    let mut pending_reasoning = Vec::new();
    apply_responses_stream_event_sync(
        v,
        event_type,
        round_state,
        on_delta,
        on_reasoning_delta,
        status_emitter.is_some().then_some(&mut pending_reasoning),
    );
    if let Some(emitter) = status_emitter {
        for delta in pending_reasoning {
            let mut ev = ProcessEvent::new(ProcessEventKind::ReasoningDelta, request_id, model);
            ev.round = round;
            ev.metadata.insert("delta".to_string(), delta);
            emit_safe(Some(emitter), ev).await;
        }
    }
}

async fn stream_one_response_round<FO, FR>(
    call: ResponsesPostCall<'_>,
    stall_retries: u32,
    callbacks: &mut StreamCallbacks<FO, FR>,
) -> Result<StreamedRound, ResponseError>
where
    FO: FnMut(String) + Send,
    FR: FnMut(String) + Send,
{
    let ResponsesPostCall {
        http,
        credentials,
        messages,
        tool_specs,
        body,
        options,
        request_id,
        round,
    } = call;
    let on_delta = &mut callbacks.on_delta;
    let on_reasoning_delta = &mut callbacks.on_reasoning_delta;
    use crate::fallback::{FallbackPolicy, effective_models};

    let models = effective_models(&options.model, options.model_fallback.as_ref());
    let default_policy = FallbackPolicy::default();
    let policy = options
        .model_fallback
        .as_ref()
        .map(|c| &c.policy)
        .unwrap_or(&default_policy);

    let mut last_err = None;
    for (i, model_str) in models.iter().enumerate() {
        if i > 0 {
            crate::fallback::emit_model_fallback(
                options.status_emitter.as_ref(),
                request_id,
                &models[i - 1],
                model_str,
                round,
            )
            .await;
        }

        let model_ref = crate::providers::parse_model_ref(model_str);
        if let Err(e) = credentials.key_for(model_ref.provider) {
            return Err(ResponseError::Chat(ChatError::Credentials(e)));
        }

        let provider = crate::chat::resolve_chat_provider(&model_ref, credentials)?;
        let body_copy = match &body {
            crate::providers::ProviderResponsesBody::Value(v) => {
                crate::providers::ProviderResponsesBody::Value(v)
            }
            crate::providers::ProviderResponsesBody::Structured(spec) => {
                crate::providers::ProviderResponsesBody::Structured(
                    crate::providers::ResponseRequestSpec {
                        input: spec.input,
                        instructions: spec.instructions,
                        tools: spec.tools,
                        previous_response_id: spec.previous_response_id,
                        tool_choice: spec.tool_choice,
                        reasoning: spec.reasoning,
                        prompt_cache_key: spec.prompt_cache_key,
                    },
                )
            }
        };
        let ctx = crate::providers::ProviderResponsesBytesContext {
            model_ref: &model_ref,
            credentials,
            body: body_copy,
            messages,
            tools: tool_specs,
            stream: true,
            options,
        };
        let req = provider.build_responses_request_bytes(&ctx);
        let header_refs: Vec<(&str, &str)> = req
            .headers
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let llm = begin_responses_llm(request_id, &model_ref, messages, tool_specs, options);

        let stream = match http
            .post_json_bytes_stream_with_headers(
                &req.url,
                req.body,
                &header_refs,
                Some(req.rate_limit_key),
            )
            .await
        {
            Ok(stream) => stream,
            Err(e) => {
                let chat_err = ChatError::Http(e);
                if i + 1 < models.len()
                    && crate::fallback::chat_error_eligible_for_fallback(&chat_err, policy)
                {
                    emit_llm_call_error(
                        options.status_emitter.as_ref(),
                        request_id,
                        model_str,
                        round,
                    );
                    last_err = Some(ResponseError::Chat(chat_err));
                    continue;
                }
                emit_llm_call_error(
                    options.status_emitter.as_ref(),
                    request_id,
                    model_str,
                    round,
                );
                if should_retry_responses_stalled_round(
                    &chat_err,
                    stall_retries,
                    &ResponsesStreamRound::default(),
                ) {
                    return Ok(StreamedRound::StallBeforeFirstToken);
                }
                return Err(ResponseError::Chat(chat_err));
            }
        };

        let mut round_state = ResponsesStreamRound::default();
        let model_used = model_ref.raw.clone();

        if model_ref.provider == crate::providers::ProviderId::Anthropic
            && !credentials.uses_gateway()
        {
            let mut acc = crate::providers::anthropic_stream::AnthropicStreamAccumulator::new();
            let mut parser = SseParser::new();
            let mut progress = HeartbeatWatch::new(http.config.stream_idle_timeout);
            futures_util::pin_mut!(stream);
            while let Some(chunk) = stream.next().await {
                if let Some(token) = &options.cancel
                    && token.is_cancelled()
                {
                    return Err(ResponseError::Cancelled);
                }
                let bytes = match chunk {
                    Ok(bytes) => bytes,
                    Err(e) => return http_stream_fail(e, stall_retries, &round_state),
                };
                let sse_outcome = match parser.push_bytes_with(&bytes, |event| {
                    let data = event.data.trim();
                    if data.is_empty() {
                        return Ok::<_, std::convert::Infallible>(ControlFlow::Continue(()));
                    }
                    if let Ok(Some(delta)) = acc.apply_sse_data(data) {
                        match delta {
                            crate::providers::anthropic_stream::AnthropicStreamDelta::Text(t) => {
                                on_delta(t);
                            }
                            crate::providers::anthropic_stream::AnthropicStreamDelta::Thinking(
                                t,
                            ) => {
                                on_reasoning_delta(t);
                            }
                        }
                    }
                    if acc.is_terminal() {
                        round_state.terminal = true;
                        return Ok(ControlFlow::Break(()));
                    }
                    Ok(ControlFlow::Continue(()))
                }) {
                    Ok(outcome) => outcome,
                    Err(SseCallbackError::Parse(e)) => {
                        return http_stream_fail(e, stall_retries, &round_state);
                    }
                    Err(SseCallbackError::Callback(never)) => match never {},
                };
                match progress.observe_chunk(
                    &parser,
                    sse_outcome.saw_model_event,
                    round_state.terminal,
                ) {
                    HeartbeatAction::Ignore => continue,
                    HeartbeatAction::Finish => {
                        round_state.terminal = true;
                        break;
                    }
                    HeartbeatAction::Stall => {
                        return http_stream_fail(heartbeat_timeout(), stall_retries, &round_state);
                    }
                    HeartbeatAction::Model => {}
                }
                if round_state.terminal {
                    break;
                }
            }
            let (outcome, thinking) = acc.into_round_outcome_with_thinking();
            round_state.response_id = uuid::Uuid::new_v4().to_string();
            round_state.content = outcome.content;
            round_state.reasoning = thinking;
            round_state.usage = outcome.usage;
            round_state.provider_blocks = outcome.provider_blocks;
            for tc in outcome.tool_calls {
                round_state.function_calls.push(StreamedFunctionCall {
                    call_id: tc.id,
                    name: tc.function.name,
                    arguments: tc.function.arguments,
                });
            }
            finish_responses_round(&llm, &model_ref, &round_state);
            return Ok(StreamedRound::Complete(Box::new(round_state), model_used));
        }

        let mut parser = SseParser::new();
        let mut progress = HeartbeatWatch::new(http.config.stream_idle_timeout);
        let mut pending_reasoning: Vec<String> = Vec::new();

        futures_util::pin_mut!(stream);
        while let Some(chunk) = stream.next().await {
            if let Some(token) = &options.cancel
                && token.is_cancelled()
            {
                return Err(ResponseError::Cancelled);
            }
            let bytes = match chunk {
                Ok(bytes) => bytes,
                Err(e) => return http_stream_fail(e, stall_retries, &round_state),
            };
            let sse_outcome = match parser.push_bytes_with(&bytes, |event| {
                let data = event.data.trim();
                if data.is_empty() {
                    return Ok::<_, std::convert::Infallible>(ControlFlow::Continue(()));
                }
                if data == "[DONE]" {
                    round_state.terminal = true;
                    return Ok(ControlFlow::Break(()));
                }
                let event_name = event.event;
                let pending_ref = options
                    .status_emitter
                    .is_some()
                    .then_some(&mut pending_reasoning);
                if try_apply_fast_responses_delta(
                    event_name,
                    data,
                    &mut round_state,
                    on_delta,
                    on_reasoning_delta,
                    pending_ref,
                ) {
                    return Ok(ControlFlow::Continue(()));
                }

                let known_responses_event =
                    event_name.is_some_and(|e| e.starts_with("response.") || e == "error");
                let v: Value = serde_json::from_str(data).unwrap_or(Value::Null);
                if !known_responses_event
                    && v.get("type").is_none()
                    && (v.get("choices").is_some() || v.get("usage").is_some())
                    && let Ok(chunk) = serde_json::from_value::<ChatCompletionChunk>(v.clone())
                    && apply_chat_completion_chunk_event(
                        &chunk,
                        &mut round_state,
                        on_delta,
                        on_reasoning_delta,
                    )
                {
                    return Ok(ControlFlow::Continue(()));
                }
                let event_type = resolve_sse_event_type(event_name, &v);
                apply_responses_stream_event_sync(
                    &v,
                    &event_type,
                    &mut round_state,
                    on_delta,
                    on_reasoning_delta,
                    options
                        .status_emitter
                        .is_some()
                        .then_some(&mut pending_reasoning),
                );
                Ok(ControlFlow::Continue(()))
            }) {
                Ok(outcome) => outcome,
                Err(SseCallbackError::Parse(e)) => {
                    return http_stream_fail(e, stall_retries, &round_state);
                }
                Err(SseCallbackError::Callback(never)) => match never {},
            };

            if let Some(emitter) = options.status_emitter.as_ref()
                && !pending_reasoning.is_empty()
            {
                for delta in pending_reasoning.drain(..) {
                    let mut ev = ProcessEvent::new(
                        ProcessEventKind::ReasoningDelta,
                        request_id,
                        &model_used,
                    );
                    ev.round = round;
                    ev.metadata.insert("delta".to_string(), delta);
                    emit_safe(Some(emitter), ev).await;
                }
            }

            let saw_terminal = round_state.terminal || round_state.chat_finish_reason.is_some();
            match progress.observe_chunk(&parser, sse_outcome.saw_model_event, saw_terminal) {
                HeartbeatAction::Ignore => continue,
                HeartbeatAction::Finish => {
                    round_state.terminal = true;
                    break;
                }
                HeartbeatAction::Stall => {
                    return http_stream_fail(heartbeat_timeout(), stall_retries, &round_state);
                }
                HeartbeatAction::Model => {}
            }
            // The response is finished; do not wait for the provider to close the
            // body (that idle tail added seconds before the turn could complete).
            if round_state.terminal {
                break;
            }
        }

        if let Some(err) = round_state.stream_error.as_ref() {
            emit_llm_call_error(
                options.status_emitter.as_ref(),
                request_id,
                model_str,
                round,
            );
            let chat_err = ChatError::Api(err.clone());
            if should_retry_responses_stalled_round(&chat_err, stall_retries, &round_state) {
                return Ok(StreamedRound::StallBeforeFirstToken);
            }
            return Err(ResponseError::StreamFailed(err.clone()));
        }

        merge_chat_tool_dispatch(&mut round_state);
        if round_state.provider_blocks.is_none() {
            round_state.provider_blocks = round_state.reasoning_trace.to_provider_blocks();
        }

        finish_responses_round(&llm, &model_ref, &round_state);
        return Ok(StreamedRound::Complete(Box::new(round_state), model_used));
    }

    let err = last_err.unwrap_or(ResponseError::Chat(ChatError::Http(
        crate::http::Error::InvalidJson("model fallback exhausted".into()),
    )));
    if let ResponseError::Chat(ref chat_err) = err
        && should_retry_responses_stalled_round(
            chat_err,
            stall_retries,
            &ResponsesStreamRound::default(),
        )
    {
        return Ok(StreamedRound::StallBeforeFirstToken);
    }
    Err(err)
}

fn emit_llm_call_error(
    status_emitter: Option<&Arc<StatusEmitter>>,
    request_id: &str,
    model: &str,
    round: u32,
) {
    if let Some(emitter) = status_emitter {
        let mut ev = ProcessEvent::new(ProcessEventKind::LlmCallError, request_id, model);
        ev.round = round;
        let emitter = Arc::clone(emitter);
        tokio::spawn(async move {
            emit_safe(Some(&emitter), ev).await;
        });
    }
}

/// Stream a Responses API completion with multi-round tool execution.
///
/// Text deltas are forwarded to `callbacks.on_delta`; reasoning text to `callbacks.on_reasoning_delta`.
#[instrument(
    skip(http, registry, hooks, guardrails, caller_messages, options, callbacks),
    fields(model = %options.model)
)]
pub async fn stream_complete_with_tools<FO, FR>(
    http: &HttpClient,
    registry: &ToolRegistry,
    hooks: &HookRegistry,
    guardrails: &GuardrailRegistry,
    caller_messages: Vec<ChatMessage>,
    options: &ChatOptions,
    callbacks: StreamCallbacks<FO, FR>,
) -> Result<StreamToolOutcome, ResponseError>
where
    FO: FnMut(String) + Send,
    FR: FnMut(String) + Send,
{
    stream_complete_with_tools_at_boundary(
        http,
        registry,
        hooks,
        guardrails,
        caller_messages,
        options,
        StreamToolHandlers::from(callbacks),
    )
    .await
}

/// Stream a Responses API tool loop and allow bounded messages at each safe round boundary.
pub async fn stream_complete_with_tools_at_boundary<FO, FR>(
    http: &HttpClient,
    registry: &ToolRegistry,
    hooks: &HookRegistry,
    guardrails: &GuardrailRegistry,
    caller_messages: Vec<ChatMessage>,
    options: &ChatOptions,
    handlers: StreamToolHandlers<FO, FR>,
) -> Result<StreamToolOutcome, ResponseError>
where
    FO: FnMut(String) + Send,
    FR: FnMut(String) + Send,
{
    let StreamToolHandlers {
        callbacks,
        round_boundary,
    } = handlers;
    let StreamCallbacks {
        mut on_delta,
        mut on_reasoning_delta,
    } = callbacks;
    let start = Instant::now();
    let request_id = options
        .request_id
        .clone()
        .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
    crate::telemetry::openinference::tag_chain(&request_id);

    let mut messages: Vec<ChatMessage> = Vec::with_capacity(caller_messages.len() + 1);
    let injected_prefix = prepend_system_messages(options, &mut messages);
    messages.extend(caller_messages);
    let mut turn_context = TurnContext::new(options, &messages);
    let chain_input = messages
        .iter()
        .rev()
        .find(|message| message.role == "user")
        .and_then(|message| message.content.as_ref())
        .map(MessageContent::text_for_summary)
        .unwrap_or_default();
    crate::telemetry::openinference::set_input_text(&chain_input);

    if !guardrails.input_is_empty().await {
        let last_user = messages
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .and_then(|m| m.content.as_ref())
            .map(MessageContent::text_for_summary)
            .filter(|t| !t.trim().is_empty())
            .unwrap_or_default();
        let (outcome, guard_name) = guardrails.run_input(&last_user).await;
        match outcome {
            GuardrailOutcome::Allow(transformed) => {
                if transformed != last_user
                    && let Some(msg) = messages.iter_mut().rev().find(|m| m.role == "user")
                    && matches!(msg.content, Some(MessageContent::Text(_)))
                {
                    msg.content = Some(MessageContent::Text(transformed));
                }
            }
            GuardrailOutcome::Block(reason) => {
                return Err(fail_response_partial(
                    ResponseError::Chat(ChatError::Guardrail(GuardrailError::new(
                        GuardrailStage::Input,
                        guard_name,
                        reason,
                    ))),
                    &messages,
                    injected_prefix,
                ));
            }
        }
    }

    let (mut all_specs, specs_rev) = registry.list_specs_with_revision().await;
    let mut active_set = ActiveToolSet::new(all_specs.clone(), options.tool_mode);
    active_set.registry_revision = Some(specs_rev);
    active_set.restore_routed_from_messages(&messages);
    let mut closing = false;
    let route_model = options
        .tool_route_model
        .as_deref()
        .unwrap_or(DEFAULT_TOOL_ROUTE_MODEL);

    let mut api_calls = 0u32;
    let mut last_prompt_tokens: Option<u32> = None;
    let mut previous_response_id = initial_previous_response_id(options);
    let mut tool_input: Option<Vec<ResponseInputItem>> = None;
    let mut stall_retries = 0u32;
    let loop_guard = new_tool_loop_guard();
    let mut last_prefix_hash = None;
    let credentials = credentials_for(options);

    let outcome = loop {
        if api_calls >= options.max_tool_rounds {
            if options.answer_after_tool_cap && !closing && api_calls > 0 {
                closing = true;
            } else {
                return Err(fail_response_partial(
                    ResponseError::MaxToolRounds(options.max_tool_rounds),
                    &messages,
                    injected_prefix,
                ));
            }
        }
        api_calls += 1;
        if let Some(logger) = &options.context_event_logger {
            logger.log(format!(
                "context responses_stream_round={} messages={} chars={}",
                api_calls,
                messages.len(),
                estimate_context_chars(&messages),
            ));
        }

        if !hooks.is_empty_for(&HookStage::PreCompletion).await {
            let last_user = messages
                .iter()
                .rev()
                .find(|m| m.role == "user")
                .and_then(|m| m.content.as_ref())
                .map(MessageContent::text_for_summary)
                .filter(|t| !t.trim().is_empty())
                .unwrap_or_default();
            hooks
                .run(
                    HookStage::PreCompletion,
                    observation_hook_ctx(
                        HookStage::PreCompletion,
                        last_user,
                        &request_id,
                        api_calls,
                        &options.model,
                    ),
                )
                .await
                .map_err(|e| {
                    fail_response_partial(
                        ResponseError::Chat(ChatError::Hook(e)),
                        &messages,
                        injected_prefix,
                    )
                })?;
        }

        let len_before_summary = messages.len();
        let mutated = maybe_summarize_messages(
            &mut messages,
            crate::chat::SummarizeMessagesCall {
                http,
                credentials: &credentials,
                config: &options.summarize_context,
                aaak_enabled: options.aaak_compression_enabled,
                aaak_model: options.aaak_compression_model.as_deref(),
                summarize_model: &options.model,
                options,
                request_id: &request_id,
                last_prompt_tokens,
            },
        )
        .await
        .map_err(|e| fail_response_partial(ResponseError::from(e), &messages, injected_prefix))?;
        if mutated {
            turn_context.rebase_after_summary(len_before_summary, &messages);
            reset_chain_after_context_mutation(&mut previous_response_id, &mut tool_input);
        }

        emit_safe(options.status_emitter.as_ref(), {
            let mut ev =
                ProcessEvent::new(ProcessEventKind::LlmCallStart, &request_id, &options.model);
            ev.round = api_calls;
            ev
        })
        .await;

        refresh_available_tools(registry, &mut all_specs, &mut active_set, options.tool_mode).await;
        let active_specs = if closing {
            None
        } else {
            active_set.specs_for_llm()
        };
        let tools_owned = active_specs.map(tools_from_registry);
        let request_messages = turn_context.apply(&messages);
        log_prefix_guard(options, active_specs, &mut last_prefix_hash);
        notify_llm_payload(options, api_calls, &request_id, &request_messages);

        if tool_input.is_some()
            && !previous_response_id
                .as_ref()
                .is_some_and(|id| !id.is_empty())
        {
            tracing::warn!(
                "responses: clearing tool_input; cannot chain without previous_response_id"
            );
            tool_input = None;
        }

        let provider = crate::chat::resolve_chat_provider(
            &crate::providers::parse_model_ref(&options.model),
            &credentials,
        )?;
        let input = response_input_for(
            provider.supports_previous_response_id(),
            &request_messages,
            &previous_response_id,
            &tool_input,
        );

        let instructions = response_instructions(options, &turn_context);
        let reasoning = reasoning_from_options(options);
        let cache_key = response_cache_key(options);
        let body = crate::providers::ProviderResponsesBody::Structured(
            crate::providers::ResponseRequestSpec {
                input: &input,
                instructions: instructions.as_deref(),
                tools: tools_owned.as_deref(),
                previous_response_id: previous_response_id.as_deref(),
                tool_choice: options.tool_choice.as_ref(),
                reasoning: reasoning.as_ref(),
                prompt_cache_key: cache_key.as_deref(),
            },
        );

        let (mut round_state, round_model) = match stream_one_response_round(
            ResponsesPostCall {
                http,
                credentials: &credentials,
                messages: &request_messages,
                tool_specs: active_specs,
                body,
                options,
                request_id: &request_id,
                round: api_calls,
            },
            stall_retries,
            &mut StreamCallbacks::new(&mut on_delta, &mut on_reasoning_delta),
        )
        .await
        {
            Ok(StreamedRound::Complete(state, model)) => (*state, model),
            Ok(StreamedRound::StallBeforeFirstToken) => {
                stall_retries += 1;
                api_calls = api_calls.saturating_sub(1);
                tracing::warn!(
                    request_id = %request_id,
                    model = %options.model,
                    attempt = stall_retries,
                    "LLM stream stalled before first token — retrying round"
                );
                sleep(Duration::from_millis(400)).await;
                continue;
            }
            Err(e) => {
                return Err(fail_response_partial(e, &messages, injected_prefix));
            }
        };
        let model_used = round_model;
        previous_response_id = if round_state.response_id.is_empty() {
            None
        } else {
            Some(round_state.response_id.clone())
        };

        // Prefer completed output when it has real `call_…` ids; streamed SSE can briefly
        // carry only the output item id (`fc_…`) before `call_id` is known.
        let calls = resolve_round_function_calls(&round_state);
        let tool_call_count = calls.len() as u32;
        let estimated_cost = round_state
            .usage
            .as_mut()
            .map(|u| apply_resolved_cost_usd(&model_used, u, u.cost_usd));

        emit_safe(options.status_emitter.as_ref(), {
            let mut ev = ProcessEvent::new(ProcessEventKind::LlmCallEnd, &request_id, &model_used);
            ev.round = api_calls;
            ev.tool_call_count = tool_call_count;
            ev.usage = round_state.usage;
            ev.estimated_cost_usd = estimated_cost;
            ev
        })
        .await;
        if let Some(tokens) = round_state
            .usage
            .as_ref()
            .map(|usage| usage.prompt_tokens)
            .filter(|tokens| *tokens > 0)
        {
            last_prompt_tokens = Some(tokens);
        }

        if !closing && !calls.is_empty() {
            let tool_calls: Vec<ToolCall> = calls
                .iter()
                .map(|call| ToolCall {
                    id: call.call_id.clone(),
                    kind: "function".to_string(),
                    function: FunctionCall {
                        name: call.name.clone(),
                        arguments: call.arguments.clone(),
                    },
                })
                .collect();

            if active_set.has_router() && is_router_call(&tool_calls) {
                let assistant_text =
                    (!round_state.content.is_empty()).then(|| round_state.content.clone());
                let outputs = handle_responses_router_round(ResponsesRouterRound {
                    http,
                    credentials: &credentials,
                    messages: &mut messages,
                    active_set: &mut active_set,
                    tool_calls: &tool_calls,
                    provider_blocks: round_state.provider_blocks.clone(),
                    assistant_text,
                    route_model,
                    options,
                    request_id: &request_id,
                    round: api_calls,
                    previous_response_id: &mut previous_response_id,
                    tool_input: &mut tool_input,
                })
                .await;
                if let Some(outputs) = outputs
                    && previous_response_id
                        .as_ref()
                        .is_some_and(|id| !id.is_empty())
                {
                    tool_input = Some(outputs);
                }
                continue;
            }

            messages.push(ChatMessage {
                role: "assistant".to_string(),
                content: if round_state.content.is_empty() {
                    None
                } else {
                    Some(MessageContent::Text(round_state.content.clone()))
                },
                tool_calls: Some(tool_calls.clone()),
                tool_call_id: None,
                name: None,
                refusal: None,
                provider_blocks: round_state.provider_blocks.clone(),
            });

            let code_allowlist = (active_set.mode() == ToolMode::Code && active_set.routed)
                .then(|| Arc::new(active_set.code_allowlist()));
            let ctx = DispatchCtx {
                hooks,
                registry,
                status_emitter: options.status_emitter.as_ref(),
                request_id: &request_id,
                round: api_calls,
                model: &model_used,
                emit_start: true,
                tool_result_max_chars: options.tool_result_max_chars,
                loop_guard: Some(&loop_guard),
                cancel: options.cancel.as_ref(),
                code_allowlist,
                code_limits: options.code_limits.clone(),
            };
            let results = futures_util::future::join_all(
                tool_calls.iter().map(|tc| dispatch_one(tc, ctx.clone())),
            )
            .await;

            let mut outputs = Vec::new();
            for (r, tc) in results.into_iter().zip(tool_calls.iter()) {
                let msg = r.map_err(|e| {
                    fail_response_partial(ResponseError::from(e), &messages, injected_prefix)
                })?;
                messages.push(msg.clone());
                let out_text = msg
                    .content
                    .as_ref()
                    .and_then(|c| c.as_text())
                    .unwrap_or("{}");
                outputs.push(ResponseInputItem::FunctionCallOutput {
                    call_id: tc.id.clone(),
                    output: out_text.to_string(),
                });
            }
            if tool_round_closes(&messages) {
                closing = true;
            }

            let mut chain_reset = false;
            if let Some(store) = &options.image_store {
                let store = store.lock().await;
                if crate::images::attach_vision_from_tool_results(&mut messages, &store) > 0 {
                    reset_chain_after_context_mutation(&mut previous_response_id, &mut tool_input);
                    chain_reset = true;
                }
            }

            if !chain_reset && options.condense_tool_messages {
                let len_before = messages.len();
                condense_tool_round(
                    &mut messages,
                    options.aaak_tool_condensing,
                    options.context_block_provider.as_ref(),
                    options.context_event_logger.as_ref(),
                );
                if messages.len() != len_before {
                    reset_chain_after_context_mutation(&mut previous_response_id, &mut tool_input);
                    chain_reset = true;
                }
            }
            if !chain_reset {
                if previous_response_id
                    .as_ref()
                    .is_some_and(|id| !id.is_empty())
                {
                    tool_input = Some(outputs);
                } else {
                    tracing::warn!(
                        "responses: missing response_id after tool round; next call uses full history"
                    );
                    tool_input = None;
                }
            }
            if let Some(boundary) = &round_boundary {
                let injected = boundary().await.map_err(|e| {
                    fail_response_partial(ResponseError::Chat(e), &messages, injected_prefix)
                })?;
                if !injected.is_empty() {
                    messages.extend(injected);
                    reset_chain_after_context_mutation(&mut previous_response_id, &mut tool_input);
                }
            }
            continue;
        }

        let mut final_content = round_state.content;
        let final_usage = round_state.usage;

        messages.push(ChatMessage {
            role: "assistant".to_string(),
            content: if final_content.is_empty() {
                None
            } else {
                Some(MessageContent::Text(final_content.clone()))
            },
            tool_calls: None,
            tool_call_id: None,
            name: None,
            refusal: None,
            provider_blocks: round_state.provider_blocks.clone(),
        });

        if !guardrails.output_is_empty().await {
            let (out_outcome, guard_name) = guardrails.run_output(&final_content).await;
            match out_outcome {
                GuardrailOutcome::Allow(transformed) => {
                    final_content = transformed;
                    if let Some(last) = messages.iter_mut().rev().find(|m| m.role == "assistant") {
                        last.content = Some(MessageContent::Text(final_content.clone()));
                    }
                }
                GuardrailOutcome::Block(reason) => {
                    return Err(fail_response_partial(
                        ResponseError::Chat(ChatError::Guardrail(GuardrailError::new(
                            GuardrailStage::Output,
                            guard_name,
                            reason,
                        ))),
                        &messages,
                        injected_prefix,
                    ));
                }
            }
        }

        break StreamToolOutcome {
            content: final_content,
            finish_reason: Some("stop".into()),
            usage: final_usage,
            request_id: request_id.clone(),
            rounds: api_calls,
            model_used,
            messages: into_conversation_messages_for_client(messages, injected_prefix, 0),
        };
    };

    tracing::info!(
        request_id = %outcome.request_id,
        model = %outcome.model_used,
        rounds = outcome.rounds,
        elapsed_ms = start.elapsed().as_secs_f64() * 1000.0,
        "responses stream_complete_with_tools finished"
    );
    crate::telemetry::openinference::set_output_text(&outcome.content);

    Ok(outcome)
}

struct ResponsesRouterRound<'a> {
    http: &'a HttpClient,
    credentials: &'a crate::providers::ProviderCredentials,
    messages: &'a mut Vec<ChatMessage>,
    active_set: &'a mut ActiveToolSet,
    tool_calls: &'a [ToolCall],
    provider_blocks: Option<Vec<Value>>,
    assistant_text: Option<String>,
    route_model: &'a str,
    options: &'a ChatOptions,
    request_id: &'a str,
    round: u32,
    previous_response_id: &'a mut Option<String>,
    tool_input: &'a mut Option<Vec<ResponseInputItem>>,
}

/// Handle a `request_tools` router round in Responses API loops.
async fn handle_responses_router_round(
    call: ResponsesRouterRound<'_>,
) -> Option<Vec<ResponseInputItem>> {
    let ResponsesRouterRound {
        http,
        credentials,
        messages,
        active_set,
        tool_calls,
        provider_blocks,
        assistant_text,
        route_model,
        options,
        request_id,
        round,
        previous_response_id,
        tool_input,
    } = call;
    let fallback_query = messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .and_then(|m| m.content.as_ref())
        .map(MessageContent::text_for_summary)
        .unwrap_or_default();
    let query = router_query_from_calls(tool_calls).unwrap_or(fallback_query);
    let user_context = user_context_for_route(messages, &query);
    let matched = resolve_tool_route(
        http,
        credentials,
        &user_context,
        active_set.dynamic_specs(),
        route_model,
        options,
        request_id,
    )
    .await;
    let catalog = (active_set.mode() == ToolMode::Code).then(|| active_set.route_catalog(&matched));
    active_set.apply_route(matched);
    let matched_names: Vec<String> = if active_set.mode() == ToolMode::Code {
        active_set.code_allowlist().into_iter().collect()
    } else {
        active_set
            .specs_for_llm()
            .unwrap_or(&[])
            .iter()
            .filter(|s| !s.static_tool && s.name != ROUTER_TOOL_NAME)
            .map(|s| s.name.clone())
            .collect()
    };
    emit_safe(options.status_emitter.as_ref(), {
        let mut ev = ProcessEvent::new(ProcessEventKind::ToolRoute, request_id, route_model);
        ev.round = round;
        ev.metadata.insert("route_query".to_string(), query);
        ev.metadata
            .insert("matched_tools".to_string(), matched_names.join(","));
        ev
    })
    .await;

    if let Some(catalog) = catalog {
        let catalog_json = serde_json::to_string(&catalog).unwrap_or_else(|_| "{}".into());
        messages.push(ChatMessage {
            role: "assistant".to_string(),
            content: assistant_text.map(MessageContent::Text),
            tool_calls: Some(tool_calls.to_vec()),
            tool_call_id: None,
            name: None,
            refusal: None,
            provider_blocks,
        });
        let mut outputs = Vec::with_capacity(tool_calls.len());
        for tc in tool_calls {
            let output_str = if tc.function.name == ROUTER_TOOL_NAME {
                catalog_json.clone()
            } else {
                r#"{"ok":false,"error":"deferred until after request_tools"}"#.to_string()
            };
            outputs.push(ResponseInputItem::FunctionCallOutput {
                call_id: tc.id.clone(),
                output: output_str.clone(),
            });
            messages.push(ChatMessage {
                role: "tool".to_string(),
                content: Some(MessageContent::Text(output_str)),
                tool_calls: None,
                tool_call_id: Some(tc.id.clone()),
                name: Some(tc.function.name.clone()),
                refusal: None,
                provider_blocks: None,
            });
        }
        Some(outputs)
    } else {
        reset_chain_after_context_mutation(previous_response_id, tool_input);
        None
    }
}

/// Clear Responses API chaining when local message history was rewritten.
fn reset_chain_after_context_mutation(
    previous_response_id: &mut Option<String>,
    tool_input: &mut Option<Vec<ResponseInputItem>>,
) {
    *previous_response_id = None;
    *tool_input = None;
}

/// Gateway-facing single-hop Responses proxy returning raw JSON bytes without intermediate `Value` DOM.
#[cfg(feature = "gateway")]
pub(crate) async fn proxy_responses_post_bytes(
    http: &HttpClient,
    credentials: &crate::providers::ProviderCredentials,
    messages: &[ChatMessage],
    body: &Value,
    options: &ChatOptions,
    request_id: &str,
) -> Result<(bytes::Bytes, crate::providers::ModelRef), ResponseError> {
    use crate::chat::post_json_bytes_raw_cancellable;
    use crate::fallback::{FallbackPolicy, effective_models};

    let models = effective_models(&options.model, options.model_fallback.as_ref());
    let default_policy = FallbackPolicy::default();
    let policy = options
        .model_fallback
        .as_ref()
        .map(|c| &c.policy)
        .unwrap_or(&default_policy);

    let mut last_err = None;
    for (i, model_str) in models.iter().enumerate() {
        if i > 0 {
            crate::fallback::emit_model_fallback(
                options.status_emitter.as_ref(),
                request_id,
                &models[i - 1],
                model_str,
                1,
            )
            .await;
        }

        let model_ref = crate::providers::parse_model_ref(model_str);
        credentials
            .key_for(model_ref.provider)
            .map_err(|e| ResponseError::Chat(ChatError::Credentials(e)))?;

        let provider = crate::chat::resolve_chat_provider(&model_ref, credentials)?;
        let ctx = crate::providers::ProviderResponsesBytesContext {
            model_ref: &model_ref,
            credentials,
            body: crate::providers::ProviderResponsesBody::Value(body),
            messages,
            tools: None,
            stream: false,
            options,
        };
        let req = provider.build_responses_request_bytes(&ctx);
        let header_refs: Vec<(&str, &str)> = req
            .headers
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let llm = begin_responses_llm(request_id, &model_ref, messages, None, options);

        match post_json_bytes_raw_cancellable(
            http,
            &req.url,
            req.body,
            &header_refs,
            Some(req.rate_limit_key),
            options.cancel.as_ref(),
        )
        .await
        {
            Ok(bytes) => {
                if provider.provider_id() == crate::providers::ProviderId::Anthropic {
                    let val: Value = serde_json::from_slice(&bytes).map_err(|e| {
                        llm.fail(&e.to_string());
                        ResponseError::Serde(e)
                    })?;
                    let normalized = provider.parse_responses_response(&val).map_err(|e| {
                        llm.fail(&e.to_string());
                        ResponseError::Chat(ChatError::Http(crate::http::Error::InvalidJson(
                            e.to_string(),
                        )))
                    })?;
                    let resp = match response_object_from_normalized(normalized) {
                        Ok(resp) => resp,
                        Err(err) => {
                            llm.fail(&err.to_string());
                            return Err(err);
                        }
                    };
                    let text = extract_output_text(&resp.output).unwrap_or_default();
                    let calls = function_calls(&resp.output);
                    let usage = resp.usage.as_ref().map(usage_from_response);
                    finish_responses_llm(&llm, &model_ref, &text, &calls, usage.as_ref());
                    let encoded = bytes::Bytes::from(
                        serde_json::to_vec(&resp).map_err(ResponseError::Serde)?,
                    );
                    return Ok((encoded, model_ref));
                }

                #[cfg(feature = "otlp")]
                if crate::telemetry::openinference::is_otlp_active()
                    && let Ok(val) = serde_json::from_slice::<Value>(&bytes)
                    && let Ok(normalized) = provider.parse_responses_response(&val)
                    && let Ok(resp) = response_object_from_normalized(normalized)
                {
                    let text = extract_output_text(&resp.output).unwrap_or_default();
                    let calls = function_calls(&resp.output);
                    let usage = resp.usage.as_ref().map(usage_from_response);
                    finish_responses_llm(&llm, &model_ref, &text, &calls, usage.as_ref());
                }
                #[cfg(not(feature = "otlp"))]
                let _ = &llm;

                return Ok((bytes, model_ref));
            }
            Err(e) => {
                llm.fail(&e.to_string());
                if i + 1 < models.len()
                    && crate::fallback::chat_error_eligible_for_fallback(&e, policy)
                {
                    last_err = Some(e);
                    continue;
                }
                return Err(ResponseError::from(e));
            }
        }
    }
    Err(last_err
        .map(ResponseError::from)
        .unwrap_or(ResponseError::Chat(ChatError::Http(
            crate::http::Error::InvalidJson("model fallback exhausted".into()),
        ))))
}

/// Gateway-facing single-hop Responses proxy (non-streaming).
#[cfg(feature = "gateway")]
pub async fn proxy_responses_post(
    http: &HttpClient,
    credentials: &crate::providers::ProviderCredentials,
    messages: &[ChatMessage],
    body: &Value,
    options: &ChatOptions,
    request_id: &str,
) -> Result<(Value, crate::providers::ModelRef), ResponseError> {
    let (resp, model_used) = provider_responses_post(ResponsesPostCall {
        http,
        credentials,
        messages,
        tool_specs: None,
        body: crate::providers::ProviderResponsesBody::Value(body),
        options,
        request_id,
        round: 1,
    })
    .await?;
    let val = serde_json::to_value(&resp).map_err(ResponseError::Serde)?;
    let model_ref = crate::providers::parse_model_ref(&model_used);
    Ok((val, model_ref))
}

/// Gateway-facing single-hop Responses proxy (streaming).
#[cfg(feature = "gateway")]
pub async fn proxy_responses_stream(
    http: &HttpClient,
    credentials: &crate::providers::ProviderCredentials,
    messages: &[ChatMessage],
    body: &Value,
    options: &ChatOptions,
    _request_id: &str,
) -> Result<
    (
        impl futures_util::Stream<Item = Result<bytes::Bytes, crate::http::Error>> + Send + use<>,
        crate::providers::ModelRef,
    ),
    ResponseError,
> {
    let model_ref = crate::providers::parse_model_ref(&options.model);
    credentials
        .key_for(model_ref.provider)
        .map_err(|e| ResponseError::Chat(ChatError::Credentials(e)))?;

    let provider = crate::chat::resolve_chat_provider(&model_ref, credentials)?;
    let ctx = crate::providers::ProviderResponsesBytesContext {
        model_ref: &model_ref,
        credentials,
        body: crate::providers::ProviderResponsesBody::Value(body),
        messages,
        tools: None,
        stream: true,
        options,
    };
    let req = provider.build_responses_request_bytes(&ctx);
    let header_refs: Vec<(&str, &str)> = req
        .headers
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let stream = http
        .post_json_bytes_stream_with_headers(
            &req.url,
            req.body,
            &header_refs,
            Some(req.rate_limit_key),
        )
        .await
        .map_err(ResponseError::Http)?;
    Ok((stream, model_ref))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::Fixture as _;
    use crate::images::{ImageStore, resolve_message_content};
    use crate::providers::resolve_provider;
    use serde_json::json;

    #[test]
    fn reset_chain_clears_previous_response_and_tool_input() {
        let mut prev = Some("resp_123".into());
        let mut tool_input = Some(vec![ResponseInputItem::FunctionCallOutput {
            call_id: "call_1".into(),
            output: "{}".into(),
        }]);
        reset_chain_after_context_mutation(&mut prev, &mut tool_input);
        assert!(prev.is_none());
        assert!(tool_input.is_none());
    }

    fn completed_event_with_message(text: &str) -> Value {
        json!({
            "type": "response.completed",
            "response": {
                "id": "resp_test",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            { "type": "output_text", "text": text }
                        ]
                    }
                ]
            }
        })
    }

    fn output_item_done_event(text: &str) -> Value {
        json!({
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [
                    { "type": "output_text", "text": text }
                ]
            }
        })
    }

    fn output_item_done_function_call() -> Value {
        json!({
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "call_id": "call_1",
                "name": "echo",
                "arguments": "{\"x\":1}"
            }
        })
    }

    fn content_part_done_event(text: &str) -> Value {
        json!({
            "type": "response.content_part.done",
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "part": {
                "type": "output_text",
                "text": text,
                "annotations": []
            }
        })
    }

    fn output_text_done_event(text: &str) -> Value {
        json!({
            "type": "response.output_text.done",
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "text": text
        })
    }

    #[tokio::test]
    async fn completed_event_recovers_message_text_when_no_deltas() {
        let v = completed_event_with_message("# Hello\n\n- **bold** item");
        let mut round_state = ResponsesStreamRound::default();
        let mut deltas = Vec::new();

        apply_responses_stream_event(ApplyResponsesStreamEvent {
            v: &v,
            event_type: "response.completed",
            round_state: &mut round_state,
            on_delta: &mut |d| deltas.push(d),
            on_reasoning_delta: &mut |_reasoning| {},
            status_emitter: None,
            request_id: "req-1",
            round: 1,
            model: "gpt-test",
        })
        .await;

        assert_eq!(round_state.content, "# Hello\n\n- **bold** item");
        assert_eq!(deltas, vec!["# Hello\n\n- **bold** item".to_string()]);
        assert_eq!(round_state.response_id, "resp_test");
    }

    #[tokio::test]
    async fn completed_event_does_not_override_streamed_content() {
        let v = completed_event_with_message("from completed event");
        let mut round_state = ResponsesStreamRound {
            content: "already streamed".into(),
            ..Default::default()
        };
        let mut deltas = Vec::new();

        apply_responses_stream_event(ApplyResponsesStreamEvent {
            v: &v,
            event_type: "response.completed",
            round_state: &mut round_state,
            on_delta: &mut |d| deltas.push(d),
            on_reasoning_delta: &mut |_reasoning| {},
            status_emitter: None,
            request_id: "req-1",
            round: 1,
            model: "gpt-test",
        })
        .await;

        assert_eq!(round_state.content, "already streamed");
        assert!(deltas.is_empty());
    }

    #[tokio::test]
    async fn output_item_done_recovers_message_text() {
        let v = output_item_done_event("hello from item done");
        let mut round_state = ResponsesStreamRound::default();
        let mut deltas = Vec::new();

        apply_responses_stream_event(ApplyResponsesStreamEvent {
            v: &v,
            event_type: "response.output_item.done",
            round_state: &mut round_state,
            on_delta: &mut |d| deltas.push(d),
            on_reasoning_delta: &mut |_reasoning| {},
            status_emitter: None,
            request_id: "req-1",
            round: 1,
            model: "gpt-test",
        })
        .await;

        assert_eq!(round_state.content, "hello from item done");
        assert_eq!(deltas, vec!["hello from item done".to_string()]);
        assert_eq!(round_state.raw_output.len(), 1);
    }

    #[tokio::test]
    async fn output_item_done_does_not_duplicate_streamed_content() {
        let v = output_item_done_event("from item done");
        let mut round_state = ResponsesStreamRound {
            content: "already streamed".into(),
            ..Default::default()
        };
        let mut deltas = Vec::new();

        apply_responses_stream_event(ApplyResponsesStreamEvent {
            v: &v,
            event_type: "response.output_item.done",
            round_state: &mut round_state,
            on_delta: &mut |d| deltas.push(d),
            on_reasoning_delta: &mut |_reasoning| {},
            status_emitter: None,
            request_id: "req-1",
            round: 1,
            model: "gpt-test",
        })
        .await;

        assert_eq!(round_state.content, "already streamed");
        assert!(deltas.is_empty());
    }

    #[tokio::test]
    async fn output_item_done_recovers_function_call() {
        let v = output_item_done_function_call();
        let mut round_state = ResponsesStreamRound::default();

        apply_responses_stream_event(ApplyResponsesStreamEvent {
            v: &v,
            event_type: "response.output_item.done",
            round_state: &mut round_state,
            on_delta: &mut |_delta| {},
            on_reasoning_delta: &mut |_reasoning| {},
            status_emitter: None,
            request_id: "req-1",
            round: 1,
            model: "gpt-test",
        })
        .await;

        assert_eq!(round_state.function_calls.len(), 1);
        assert_eq!(round_state.function_calls[0].name, "echo");
        assert_eq!(round_state.function_calls[0].arguments, "{\"x\":1}");
    }

    #[tokio::test]
    async fn arguments_done_without_name_keeps_arguments_until_item_done() {
        let mut round_state = ResponsesStreamRound::default();
        apply_responses_stream_event(ApplyResponsesStreamEvent {
            v: &json!({
                "type": "response.function_call_arguments.done",
                "call_id": "call_1",
                "arguments": "{\"query\":\"intuit IES\"}"
            }),
            event_type: "response.function_call_arguments.done",
            round_state: &mut round_state,
            on_delta: &mut |_delta| {},
            on_reasoning_delta: &mut |_reasoning| {},
            status_emitter: None,
            request_id: "req-1",
            round: 1,
            model: "gpt-6-luna",
        })
        .await;
        apply_responses_stream_event(ApplyResponsesStreamEvent {
            v: &json!({
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "web_search",
                    "arguments": ""
                }
            }),
            event_type: "response.output_item.done",
            round_state: &mut round_state,
            on_delta: &mut |_delta| {},
            on_reasoning_delta: &mut |_reasoning| {},
            status_emitter: None,
            request_id: "req-1",
            round: 1,
            model: "gpt-6-luna",
        })
        .await;

        assert_eq!(round_state.function_calls.len(), 1);
        assert_eq!(round_state.function_calls[0].name, "web_search");
        assert_eq!(
            round_state.function_calls[0].arguments,
            "{\"query\":\"intuit IES\"}"
        );
    }

    #[tokio::test]
    async fn completed_event_parses_output_per_item_on_batch_failure() {
        let v = json!({
            "type": "response.completed",
            "response": {
                "id": "resp_test",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            { "type": "output_text", "text": "recovered" }
                        ]
                    },
                    { "type": "unknown_future_type", "data": 1 }
                ]
            }
        });
        let mut round_state = ResponsesStreamRound::default();
        let mut deltas = Vec::new();

        apply_responses_stream_event(ApplyResponsesStreamEvent {
            v: &v,
            event_type: "response.completed",
            round_state: &mut round_state,
            on_delta: &mut |d| deltas.push(d),
            on_reasoning_delta: &mut |_reasoning| {},
            status_emitter: None,
            request_id: "req-1",
            round: 1,
            model: "gpt-test",
        })
        .await;

        assert_eq!(round_state.content, "recovered");
        assert_eq!(deltas, vec!["recovered".to_string()]);
    }

    #[tokio::test]
    async fn terminal_events_stop_the_stream_reader() {
        for event_type in [
            "response.completed",
            "response.incomplete",
            "response.failed",
        ] {
            let mut round_state = ResponsesStreamRound::default();
            apply_responses_stream_event(ApplyResponsesStreamEvent {
                v: &json!({ "type": event_type, "response": { "id": "resp_test" } }),
                event_type,
                round_state: &mut round_state,
                on_delta: &mut |_delta| {},
                on_reasoning_delta: &mut |_reasoning| {},
                status_emitter: None,
                request_id: "req-1",
                round: 1,
                model: "gpt-test",
            })
            .await;
            assert!(round_state.terminal, "{event_type} should end the round");
        }

        let mut mid_round = ResponsesStreamRound::default();
        apply_responses_stream_event(ApplyResponsesStreamEvent {
            v: &json!({ "type": "response.output_text.delta", "delta": "hi" }),
            event_type: "response.output_text.delta",
            round_state: &mut mid_round,
            on_delta: &mut |_delta| {},
            on_reasoning_delta: &mut |_reasoning| {},
            status_emitter: None,
            request_id: "req-1",
            round: 1,
            model: "gpt-test",
        })
        .await;
        assert!(!mid_round.terminal, "deltas must not end the round");
    }

    #[test]
    fn anthropic_message_stop_is_terminal() {
        use crate::providers::anthropic_stream::AnthropicStreamAccumulator as Acc;
        assert!(Acc::is_terminal_sse_data(r#"{"type":"message_stop"}"#));
        assert!(Acc::is_terminal_sse_data("[DONE]"));
        assert!(!Acc::is_terminal_sse_data(
            r#"{"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}"#
        ));
    }

    #[tokio::test]
    async fn content_part_done_recovers_message_text() {
        let v = content_part_done_event("hello from content part");
        let mut round_state = ResponsesStreamRound::default();
        let mut deltas = Vec::new();

        apply_responses_stream_event(ApplyResponsesStreamEvent {
            v: &v,
            event_type: "response.content_part.done",
            round_state: &mut round_state,
            on_delta: &mut |d| deltas.push(d),
            on_reasoning_delta: &mut |_reasoning| {},
            status_emitter: None,
            request_id: "req-1",
            round: 1,
            model: "gpt-test",
        })
        .await;

        assert_eq!(round_state.content, "hello from content part");
        assert_eq!(deltas, vec!["hello from content part".to_string()]);
    }

    #[tokio::test]
    async fn output_text_done_recovers_message_text() {
        let v = output_text_done_event("hello from output_text.done");
        let mut round_state = ResponsesStreamRound::default();
        let mut deltas = Vec::new();

        apply_responses_stream_event(ApplyResponsesStreamEvent {
            v: &v,
            event_type: "response.output_text.done",
            round_state: &mut round_state,
            on_delta: &mut |d| deltas.push(d),
            on_reasoning_delta: &mut |_reasoning| {},
            status_emitter: None,
            request_id: "req-1",
            round: 1,
            model: "gpt-test",
        })
        .await;

        assert_eq!(round_state.content, "hello from output_text.done");
        assert_eq!(deltas, vec!["hello from output_text.done".to_string()]);
    }

    #[test]
    fn resolve_sse_event_type_prefers_json_then_sse_line() {
        let with_json = json!({"type": "response.completed"});
        assert_eq!(
            resolve_sse_event_type(Some("response.output_item.done"), &with_json),
            "response.completed"
        );
        let without_json = json!({"item": {}});
        assert_eq!(
            resolve_sse_event_type(Some("response.output_item.done"), &without_json),
            "response.output_item.done"
        );
    }

    #[test]
    fn extract_sse_error_message_from_response_failed() {
        let v = json!({
            "type": "response.failed",
            "response": {
                "id": "resp_fail",
                "status": "failed",
                "error": {
                    "code": "invalid_request_error",
                    "message": "context length exceeded"
                }
            }
        });
        assert_eq!(
            extract_sse_error_message(&v),
            Some("invalid_request_error: context length exceeded".to_string())
        );
    }

    #[test]
    fn extract_sse_error_message_from_error_event() {
        let v = json!({
            "type": "error",
            "error": {
                "type": "rate_limit_error",
                "message": "Rate limit reached"
            }
        });
        assert_eq!(
            extract_sse_error_message(&v),
            Some("rate_limit_error: Rate limit reached".to_string())
        );
    }

    #[tokio::test]
    async fn response_failed_sets_stream_error_on_round_state() {
        let v = json!({
            "type": "response.failed",
            "response": {
                "id": "resp_fail",
                "status": "failed",
                "error": {
                    "code": "server_error",
                    "message": "Internal server error"
                }
            }
        });
        let mut round_state = ResponsesStreamRound::default();

        apply_responses_stream_event(ApplyResponsesStreamEvent {
            v: &v,
            event_type: "response.failed",
            round_state: &mut round_state,
            on_delta: &mut |_delta| {},
            on_reasoning_delta: &mut |_reasoning| {},
            status_emitter: None,
            request_id: "req-1",
            round: 1,
            model: "gpt-test",
        })
        .await;

        assert_eq!(
            round_state.stream_error,
            Some("server_error: Internal server error".to_string())
        );
        assert_eq!(round_state.response_id, "resp_fail");
    }

    #[test]
    fn responses_stall_retry_before_first_token() {
        let err = ChatError::Api("error decoding response body".into());
        let empty = ResponsesStreamRound::default();
        assert!(should_retry_responses_stalled_round(&err, 0, &empty));
        assert!(should_retry_responses_stalled_round(&err, 1, &empty));
    }

    #[test]
    fn responses_stall_retry_respects_max_attempts() {
        let err = ChatError::Api("error decoding response body".into());
        let empty = ResponsesStreamRound::default();
        assert!(!should_retry_responses_stalled_round(&err, 2, &empty));
    }

    #[test]
    fn responses_stall_retry_skips_after_tokens_or_tools() {
        let err = ChatError::Api("error decoding response body".into());
        let with_content = ResponsesStreamRound {
            content: "hello".into(),
            ..ResponsesStreamRound::default()
        };
        assert!(!should_retry_responses_stalled_round(
            &err,
            0,
            &with_content
        ));

        let with_reasoning = ResponsesStreamRound {
            reasoning: "thinking".into(),
            ..ResponsesStreamRound::default()
        };
        assert!(!should_retry_responses_stalled_round(
            &err,
            0,
            &with_reasoning
        ));

        let with_tools = ResponsesStreamRound {
            function_calls: vec![StreamedFunctionCall {
                call_id: "call_1".into(),
                name: "read".into(),
                arguments: "{}".into(),
            }],
            ..ResponsesStreamRound::default()
        };
        assert!(!should_retry_responses_stalled_round(&err, 0, &with_tools));
        assert!(responses_round_tools_started(&with_tools));
        assert!(!responses_round_tools_started(
            &ResponsesStreamRound::default()
        ));
    }

    #[test]
    fn responses_stall_retry_skips_non_transient_stream_error() {
        let err = ChatError::Api("server_error: Internal server error".into());
        let empty = ResponsesStreamRound::default();
        assert!(!should_retry_responses_stalled_round(&err, 0, &empty));

        let gateway = ChatError::Http(crate::http::Error::Unsuccessful {
            status: reqwest::StatusCode::BAD_GATEWAY,
            preview: "error code: 502".into(),
            len: 16,
            retry_after: None,
        });
        assert!(!should_retry_responses_stalled_round(&gateway, 0, &empty));
    }

    #[test]
    fn function_call_output_item_accepts_id_alias() {
        let item = json!({
            "type": "function_call",
            "id": "call_alias",
            "name": "echo",
            "arguments": "{\"x\":1}"
        });
        let parsed: ResponseOutputItem = serde_json::from_value(item).or_fail_with("parse");
        match parsed {
            ResponseOutputItem::FunctionCall {
                id,
                call_id,
                name,
                arguments,
            } => {
                assert_eq!(id.as_deref(), Some("call_alias"));
                assert!(call_id.is_empty());
                assert_eq!(effective_function_call_id(&call_id, &id), "call_alias");
                assert_eq!(name, "echo");
                assert_eq!(arguments, "{\"x\":1}");
            }
            other => panic!("unexpected variant: {other:?}"),
        }
    }

    #[test]
    fn chat_completion_chunk_without_id_is_accepted() {
        let chunk: ChatCompletionChunk = serde_json::from_value(json!({
            "choices": [{
                "index": 0,
                "delta": { "content": "hello" },
                "finish_reason": null
            }]
        }))
        .or_fail();
        let mut round_state = ResponsesStreamRound::default();
        let mut deltas = Vec::new();
        assert!(apply_chat_completion_chunk_event(
            &chunk,
            &mut round_state,
            &mut |d| deltas.push(d),
            &mut |_| {},
        ));
        assert_eq!(round_state.content, "hello");
        assert_eq!(deltas, vec!["hello".to_string()]);
    }

    #[test]
    fn function_call_with_item_id_and_call_id_deserializes() {
        let j = json!({
            "id": "fc_abc",
            "type": "function_call",
            "status": "completed",
            "arguments": "{\"path\":\".\"}",
            "call_id": "call_xyz",
            "name": "list_dir"
        });
        let parsed = serde_json::from_value::<ResponseOutputItem>(j.clone());
        assert!(parsed.is_ok(), "parse failed: {:?}", parsed.err());
        match parsed.or_fail() {
            ResponseOutputItem::FunctionCall {
                id,
                call_id,
                name,
                arguments,
            } => {
                assert_eq!(id.as_deref(), Some("fc_abc"));
                assert_eq!(call_id, "call_xyz");
                assert_eq!(name, "list_dir");
                assert_eq!(arguments, "{\"path\":\".\"}");
            }
            other => panic!("unexpected variant: {other:?}"),
        }
    }

    #[test]
    fn explicit_call_id_ignores_item_id_alias() {
        let event = json!({
            "type": "response.function_call_arguments.done",
            "item_id": "fc_abc",
            "name": "list_dir",
            "arguments": "{\"path\":\".\"}"
        });
        assert!(explicit_call_id_from_value(&event).is_none());
        let with_call_id = json!({
            "type": "response.function_call_arguments.done",
            "item_id": "fc_abc",
            "call_id": "call_xyz",
            "name": "list_dir",
            "arguments": "{\"path\":\".\"}"
        });
        assert_eq!(
            explicit_call_id_from_value(&with_call_id).as_deref(),
            Some("call_xyz")
        );
    }

    #[test]
    fn completed_output_overrides_stale_streamed_function_call_ids() {
        let mut round_state = ResponsesStreamRound::default();
        round_state.function_calls.push(StreamedFunctionCall {
            call_id: "fc_wrong".into(),
            name: "list_dir".into(),
            arguments: "{\"path\":\".\"}".into(),
        });
        round_state.raw_output = vec![ResponseOutputItem::FunctionCall {
            id: Some("fc_abc".into()),
            call_id: "call_xyz".into(),
            name: "list_dir".into(),
            arguments: "{\"path\":\".\"}".into(),
        }];

        let resolved = resolve_round_function_calls(&round_state);
        assert_eq!(resolved.len(), 1);
        assert_eq!(resolved[0].call_id, "call_xyz");
    }

    #[test]
    fn resolve_keeps_streamed_arguments_when_output_item_is_empty() {
        let mut round_state = ResponsesStreamRound::default();
        round_state.function_calls.push(StreamedFunctionCall {
            call_id: "call_1".into(),
            name: String::new(),
            arguments: "{\"query\":\"intuit IES\"}".into(),
        });
        round_state.raw_output = vec![ResponseOutputItem::FunctionCall {
            id: None,
            call_id: "call_1".into(),
            name: "web_search".into(),
            arguments: String::new(),
        }];

        let resolved = resolve_round_function_calls(&round_state);
        assert_eq!(resolved.len(), 1);
        assert_eq!(resolved[0].name, "web_search");
        assert_eq!(resolved[0].arguments, "{\"query\":\"intuit IES\"}");
    }

    #[test]
    fn resolve_prefers_streamed_call_ids_when_completed_only_has_fc() {
        let mut round_state = ResponsesStreamRound::default();
        round_state.function_calls.push(StreamedFunctionCall {
            call_id: "call_xyz".into(),
            name: "list_dir".into(),
            arguments: "{\"path\":\".\"}".into(),
        });
        round_state.raw_output = vec![ResponseOutputItem::FunctionCall {
            id: Some("fc_abc".into()),
            call_id: String::new(),
            name: "list_dir".into(),
            arguments: "{\"path\":\".\"}".into(),
        }];

        let resolved = resolve_round_function_calls(&round_state);
        assert_eq!(resolved[0].call_id, "call_xyz");
    }

    #[test]
    fn assistant_reasoning_item_is_replayed_before_the_function_call() {
        let messages = vec![ChatMessage {
            role: "assistant".into(),
            content: None,
            tool_calls: Some(vec![ToolCall {
                id: "call_1".into(),
                kind: "function".into(),
                function: FunctionCall {
                    name: "echo".into(),
                    arguments: "{}".into(),
                },
            }]),
            tool_call_id: None,
            name: None,
            refusal: None,
            provider_blocks: Some(vec![json!({
                "type": "reasoning",
                "id": "rs_1",
                "encrypted_content": "blob",
                "summary": []
            })]),
        }];
        let ResponseInput::Items(items) = chat_messages_to_response_input(&messages) else {
            panic!("expected items");
        };
        assert_eq!(items.len(), 2);
        let ResponseInputItem::Raw(reasoning) = &items[0] else {
            panic!("expected raw reasoning");
        };
        assert_eq!(reasoning["encrypted_content"], "blob");
        let ResponseInputItem::FunctionCall { call_id, .. } = &items[1] else {
            panic!("expected function call");
        };
        assert_eq!(call_id, "call_1");
        let wire = serde_json::to_value(&items[0]).or_fail();
        assert!(wire.get("Raw").is_none());
        assert_eq!(wire["type"], "reasoning");
        assert_eq!(wire["id"], "rs_1");
    }

    #[test]
    fn resolved_image_parts_map_to_response_input() {
        let mut store = ImageStore::default();
        let hash = store.insert_from_bytes("horse.png", b"\x89PNG\r\n\x1a\n");
        let messages = vec![ChatMessage {
            role: "user".into(),
            content: Some(resolve_message_content(
                &MessageContent::Parts(vec![
                    ContentPart::Text {
                        text: "what is this?".into(),
                    },
                    ContentPart::ImageRef {
                        hash,
                        filename: Some("horse.png".into()),
                    },
                ]),
                &store,
            )),
            tool_calls: None,
            tool_call_id: None,
            name: None,
            refusal: None,
            provider_blocks: None,
        }];
        let ResponseInput::Items(items) = chat_messages_to_response_input(&messages) else {
            panic!("expected items");
        };
        let ResponseInputItem::Message { content, .. } = &items[0] else {
            panic!("expected message");
        };
        let arr = content.as_array().or_fail_with("multipart content");
        assert!(
            arr.iter()
                .any(|p| p.get("type").and_then(|v| v.as_str()) == Some("input_image"))
        );
    }

    #[test]
    fn chat_messages_to_response_input_maps_user_image_parts() {
        let messages = vec![ChatMessage {
            role: "user".into(),
            content: Some(MessageContent::Parts(vec![
                ContentPart::Text {
                    text: "what is this?".into(),
                },
                ContentPart::ImageUrl {
                    image_url: crate::openai::ImageUrl {
                        url: "data:image/png;base64,abc".into(),
                        detail: None,
                    },
                },
            ])),
            tool_calls: None,
            tool_call_id: None,
            name: None,
            refusal: None,
            provider_blocks: None,
        }];
        let ResponseInput::Items(items) = chat_messages_to_response_input(&messages) else {
            panic!("expected items");
        };
        assert_eq!(items.len(), 1);
        let ResponseInputItem::Message { role, content } = &items[0] else {
            panic!("expected message");
        };
        assert_eq!(role, "user");
        let arr = content.as_array().or_fail_with("multipart content");
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0]["type"], "input_text");
        assert_eq!(arr[1]["type"], "input_image");
        assert_eq!(arr[1]["image_url"], "data:image/png;base64,abc");
    }

    #[test]
    fn chat_messages_to_response_input_maps_user_pdf_parts() {
        let messages = vec![ChatMessage {
            role: "user".into(),
            content: Some(MessageContent::Parts(vec![
                ContentPart::Text {
                    text: "summarize".into(),
                },
                ContentPart::File {
                    file: crate::openai::FileContent {
                        file_data: Some("data:application/pdf;base64,QQ==".into()),
                        file_id: None,
                        filename: Some("note.pdf".into()),
                    },
                },
            ])),
            tool_calls: None,
            tool_call_id: None,
            name: None,
            refusal: None,
            provider_blocks: None,
        }];
        let ResponseInput::Items(items) = chat_messages_to_response_input(&messages) else {
            panic!("expected items");
        };
        let ResponseInputItem::Message { content, .. } = &items[0] else {
            panic!("expected message");
        };
        let arr = content.as_array().or_fail_with("multipart content");
        assert_eq!(arr[1]["type"], "input_file");
        assert_eq!(arr[1]["filename"], "note.pdf");
        assert_eq!(arr[1]["file_data"], "data:application/pdf;base64,QQ==");
    }

    #[test]
    fn chat_messages_to_response_input_drops_orphan_tool_results() {
        let messages = vec![
            ChatMessage {
                role: "assistant".into(),
                content: None,
                tool_calls: Some(vec![ToolCall {
                    id: "call_ok".into(),
                    kind: "function".into(),
                    function: FunctionCall {
                        name: "echo".into(),
                        arguments: "{}".into(),
                    },
                }]),
                tool_call_id: None,
                name: None,
                refusal: None,
                provider_blocks: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: Some(MessageContent::Text("ok".into())),
                tool_calls: None,
                tool_call_id: Some("call_ok".into()),
                name: Some("echo".into()),
                refusal: None,
                provider_blocks: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: Some(MessageContent::Text("orphan".into())),
                tool_calls: None,
                tool_call_id: Some("call_missing".into()),
                name: Some("echo".into()),
                refusal: None,
                provider_blocks: None,
            },
        ];
        let ResponseInput::Items(items) = chat_messages_to_response_input(&messages) else {
            panic!("expected items");
        };
        let outputs: Vec<_> = items
            .iter()
            .filter_map(|i| match i {
                ResponseInputItem::FunctionCallOutput { call_id, .. } => Some(call_id.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(outputs, vec!["call_ok"]);
    }

    #[test]
    fn next_response_input_requires_previous_response_id_to_chain() {
        let messages = vec![ChatMessage::text("user", "hi")];
        let tool_input = Some(vec![ResponseInputItem::FunctionCallOutput {
            call_id: "call_1".into(),
            output: "{}".into(),
        }]);
        let ResponseInput::Items(items) = next_response_input(&messages, &None, &tool_input) else {
            panic!("expected items");
        };
        assert!(
            items
                .iter()
                .all(|i| !matches!(i, ResponseInputItem::FunctionCallOutput { .. })),
            "orphan outputs must not be sent without previous_response_id"
        );

        let ResponseInput::Items(chained) =
            next_response_input(&messages, &Some("resp_1".into()), &tool_input)
        else {
            panic!("expected items");
        };
        assert!(matches!(
            chained.as_slice(),
            [ResponseInputItem::FunctionCallOutput { call_id, .. }] if call_id == "call_1"
        ));
    }

    #[test]
    fn response_body_includes_previous_response_id_from_extra_json() {
        let options = ChatOptions {
            extra_json: Some(json!({"previous_response_id": "resp_tool"})),
            model: "mock".into(),
            ..Default::default()
        };
        let prev = initial_previous_response_id(&options);
        assert_eq!(prev.as_deref(), Some("resp_tool"));

        let req = ResponseCreateRequest {
            model: options.model.clone(),
            input: ResponseInput::Text("continue".into()),
            instructions: None,
            tools: None,
            stream: None,
            previous_response_id: prev,
            tool_choice: None,
            reasoning: None,
            prompt_cache_key: None,
        };
        let mut body = serde_json::to_value(&req).or_fail();
        if let Some(extra) = &options.extra_json
            && let (Value::Object(b), Value::Object(e)) = (&mut body, extra)
        {
            for (k, v) in e {
                b.insert(k.clone(), v.clone());
            }
        }
        let provider = resolve_provider(&crate::providers::parse_model_ref("mock"))
            .or_fail_with("openai compat");
        shape_responses_body(&mut body, provider.as_ref());
        assert_eq!(
            body.get("previous_response_id").and_then(|v| v.as_str()),
            Some("resp_tool")
        );
    }

    #[test]
    fn usage_from_response_json_reads_cached_tokens() {
        let usage = usage_from_response_json(&json!({
            "input_tokens": 120,
            "output_tokens": 10,
            "total_tokens": 130,
            "input_tokens_details": { "cached_tokens": 90 }
        }));
        assert_eq!(usage.prompt_tokens, 120);
        assert_eq!(usage.cached_tokens, Some(90));
    }

    #[test]
    fn shape_responses_body_strips_prev_id_for_groq() {
        let mut body = json!({
            "model": "groq:llama",
            "previous_response_id": "resp_1",
            "store": true,
            "prompt_cache_key": "key"
        });
        let provider = resolve_provider(&crate::providers::parse_model_ref("groq:llama"))
            .or_fail_with("groq is chat");
        shape_responses_body(&mut body, provider.as_ref());
        assert!(body.get("previous_response_id").is_none());
        assert!(body.get("store").is_none());
        assert!(body.get("prompt_cache_key").is_none());
    }

    #[test]
    fn shape_responses_body_strips_prompt_cache_key_for_anthropic() {
        let mut body = json!({
            "model": "anthropic:claude",
            "prompt_cache_key": "key"
        });
        let provider = resolve_provider(&crate::providers::parse_model_ref(
            "anthropic:claude-sonnet-4",
        ))
        .or_fail_with("anthropic is chat");
        shape_responses_body(&mut body, provider.as_ref());
        assert!(body.get("prompt_cache_key").is_none());
    }

    #[test]
    fn shape_responses_body_keeps_fields_for_openai_and_xai() {
        let mut openai_body = json!({
            "model": "gpt-4o",
            "previous_response_id": "resp_1",
            "store": true,
            "prompt_cache_key": "key"
        });
        let openai = resolve_provider(&crate::providers::parse_model_ref("openai:gpt-4o"))
            .or_fail_with("openai is chat");
        shape_responses_body(&mut openai_body, openai.as_ref());
        assert_eq!(
            openai_body
                .get("previous_response_id")
                .and_then(|v| v.as_str()),
            Some("resp_1")
        );
        assert_eq!(
            openai_body.get("store").and_then(|v| v.as_bool()),
            Some(true)
        );
        assert_eq!(
            openai_body.get("prompt_cache_key").and_then(|v| v.as_str()),
            Some("key")
        );

        let mut xai_body = json!({
            "model": "xai:grok",
            "previous_response_id": "resp_2",
            "prompt_cache_key": "conv"
        });
        let xai = resolve_provider(&crate::providers::parse_model_ref("xai:grok-4"))
            .or_fail_with("xai is chat");
        shape_responses_body(&mut xai_body, xai.as_ref());
        assert_eq!(
            xai_body
                .get("previous_response_id")
                .and_then(|v| v.as_str()),
            Some("resp_2")
        );
        assert_eq!(
            xai_body.get("prompt_cache_key").and_then(|v| v.as_str()),
            Some("conv")
        );
    }

    #[test]
    fn fast_responses_delta_handles_text_and_reasoning_without_value() {
        let mut round_state = ResponsesStreamRound::default();
        let mut text = String::new();
        let mut reasoning = String::new();
        let mut pending = Vec::new();
        let mut on_delta = |d: String| text.push_str(&d);
        let mut on_reasoning = |d: String| reasoning.push_str(&d);

        assert!(try_apply_fast_responses_delta(
            Some("response.output_text.delta"),
            r#"{"type":"response.output_text.delta","delta":"hello "}"#,
            &mut round_state,
            &mut on_delta,
            &mut on_reasoning,
            Some(&mut pending),
        ));
        assert!(try_apply_fast_responses_delta(
            None,
            r#"{"type":"response.reasoning_text.delta","delta":"think"}"#,
            &mut round_state,
            &mut on_delta,
            &mut on_reasoning,
            Some(&mut pending),
        ));
        // Non-string delta falls back to full Value parsing.
        assert!(!try_apply_fast_responses_delta(
            Some("response.output_text.delta"),
            r#"{"type":"response.output_text.delta","delta":{"text":"nested"}}"#,
            &mut round_state,
            &mut on_delta,
            &mut on_reasoning,
            Some(&mut pending),
        ));
        assert_eq!(text, "hello ");
        assert_eq!(reasoning, "think");
        assert_eq!(pending, vec!["think"]);
    }

    #[test]
    fn turn_context_leads_full_history_and_is_not_repeated_on_a_chain() {
        use crate::chat::SystemPromptBlock;

        let options = ChatOptions {
            volatile_suffix_blocks: Some(vec![
                SystemPromptBlock::uncached("agent persona"),
                SystemPromptBlock::uncached(""),
            ]),
            ..Default::default()
        };
        let messages = vec![ChatMessage::text("user", "hi")];
        let turn_context = TurnContext::new(&options, &messages);
        let request = turn_context.apply(&messages);
        let tool_input = Some(vec![ResponseInputItem::FunctionCallOutput {
            call_id: "call_1".into(),
            output: "{}".into(),
        }]);

        let ResponseInput::Items(full) = response_input_for(true, &request, &None, &tool_input)
        else {
            panic!("expected items");
        };
        assert!(matches!(
            full.as_slice(),
            [ResponseInputItem::Message { role, content }]
                if role == "user"
                    && content == "<turn_context>\nagent persona\n</turn_context>\n\nhi"
        ));

        let ResponseInput::Items(chained) =
            response_input_for(true, &request, &Some("resp_1".into()), &tool_input)
        else {
            panic!("expected items");
        };
        assert!(matches!(
            chained.as_slice(),
            [ResponseInputItem::FunctionCallOutput { .. }]
        ));
    }

    #[test]
    fn turn_context_without_a_user_goes_into_instructions() {
        use crate::chat::SystemPromptBlock;

        let options = ChatOptions {
            system_prompt: Some("base".into()),
            volatile_suffix_blocks: Some(vec![SystemPromptBlock::uncached("todos")]),
            ..Default::default()
        };
        let turn_context = TurnContext::new(&options, &[ChatMessage::text("assistant", "hi")]);
        assert_eq!(
            response_instructions(&options, &turn_context).as_deref(),
            Some("base\n\n<turn_context>\ntodos\n</turn_context>")
        );
    }
}

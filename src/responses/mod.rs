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

mod boundary;
mod completion;
mod event;
mod output;
mod proxy;
mod response_finish;
mod response_message;
mod round;
mod sse_format;
mod tool;
mod tool_loop;
mod types;

pub use boundary::stream_complete_with_tools_at_boundary;
#[cfg(test)]
use completion::apply_chat_completion_chunk_event;
pub use completion::complete_from_messages;
use completion::reset_chain_after_context_mutation;
#[cfg(test)]
use event::apply_responses_stream_event;
use output::resolve_round_function_calls;
#[cfg(test)]
use output::{effective_function_call_id, explicit_call_id_from_value};
use proxy::handle_responses_router_round;
#[cfg(feature = "gateway")]
pub(crate) use proxy::proxy_responses_post_bytes;
#[cfg(feature = "gateway")]
pub use proxy::{proxy_responses_post, proxy_responses_stream};
use response_finish::initial_previous_response_id;
#[cfg(test)]
use response_finish::{shape_responses_body, usage_from_response_json};
pub(crate) use response_message::chat_messages_to_response_input;
use response_message::next_response_input;
pub use response_message::stream_response;
#[cfg(test)]
use response_message::{
    responses_round_tools_started, should_retry_responses_stalled_round,
    try_apply_fast_responses_delta,
};
use round::stream_one_response_round;
#[cfg(test)]
use sse_format::{extract_sse_error_message, resolve_sse_event_type};
use tool::tools_from_registry;
pub use tool::{complete_with_tools, stream_complete_with_tools};
#[cfg(test)]
use types::{ApplyResponsesStreamEvent, ResponsesStreamRound, StreamedFunctionCall};
pub use types::{ResponseInput, ResponseTool};
use types::{ResponsesPostCall, ResponsesRouterRound, StreamedRound};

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

#[cfg(test)]
mod tests;

use super::tool_loop::responses_tool_loop;
use super::types::{ResponsesStreamRound, StreamedFunctionCall};
use super::*;

pub(super) fn can_chain_tool_input(
    previous_response_id: &Option<String>,
    tool_input: &Option<Vec<ResponseInputItem>>,
) -> bool {
    previous_response_id
        .as_ref()
        .is_some_and(|id| !id.is_empty())
        && tool_input.as_ref().is_some_and(|items| !items.is_empty())
}

pub(super) fn tools_from_registry(specs: &[ToolSpec]) -> Vec<ResponseTool> {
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

pub(super) fn merge_chat_tool_dispatch(round_state: &mut ResponsesStreamRound) {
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

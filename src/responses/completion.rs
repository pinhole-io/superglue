use super::response_message::should_retry_responses_stalled_round;
use super::tool_loop::responses_tool_loop;
use super::types::ResponsesStreamRound;
use super::*;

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

pub(super) fn image_detail_to_api(detail: &ImageDetail) -> &'static str {
    match detail {
        ImageDetail::Auto => "auto",
        ImageDetail::Low => "low",
        ImageDetail::High => "high",
    }
}

pub(super) fn heartbeat_timeout() -> crate::http::Error {
    tracing::warn!("LLM stream heartbeats carried no model tokens");
    crate::http::Error::StreamTimeout {
        phase: crate::http::StreamTimeoutPhase::Idle,
    }
}

pub(super) fn http_stream_fail(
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

pub(super) fn apply_chat_completion_chunk_event(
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

pub(super) fn emit_llm_call_error(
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

/// Clear Responses API chaining when local message history was rewritten.
pub(super) fn reset_chain_after_context_mutation(
    previous_response_id: &mut Option<String>,
    tool_input: &mut Option<Vec<ResponseInputItem>>,
) {
    *previous_response_id = None;
    *tool_input = None;
}

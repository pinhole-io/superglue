use super::output::{
    deliver_output_text_if_needed, explicit_call_id_from_value, extract_output_text,
    extract_reasoning_summaries_from_output, ingest_stream_output_item,
    push_streamed_function_call,
};
use super::response_finish::usage_from_response_json;
use super::response_message::parse_response_output_items;
use super::sse_format::{extract_sse_error_message, extract_stream_delta};
use super::types::{ResponsesStreamRound, StreamedFunctionCall};
use super::*;

pub(super) fn apply_responses_stream_event_sync(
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
pub(super) async fn apply_responses_stream_event<FO, FR>(
    args: ApplyResponsesStreamEvent<'_, FO, FR>,
) where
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

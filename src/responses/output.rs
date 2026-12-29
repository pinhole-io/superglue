use super::types::{ResponsesStreamRound, StreamedFunctionCall};
use super::*;

pub(super) fn extract_output_text(output: &[ResponseOutputItem]) -> Option<String> {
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

pub(super) fn effective_function_call_id(call_id: &str, id: &Option<String>) -> String {
    if !call_id.is_empty() {
        call_id.to_string()
    } else {
        id.clone().unwrap_or_default()
    }
}

pub(super) fn looks_like_function_call_id(id: &str) -> bool {
    id.starts_with("call_")
}

/// Prefer completed output when it has real `call_…` ids; otherwise keep streamed ids
/// (completed items sometimes only carry `fc_…` output item ids).
pub(super) fn fill_missing_call_fields(
    target: &mut [StreamedFunctionCall],
    donor: &[StreamedFunctionCall],
) {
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

pub(super) fn resolve_round_function_calls(
    round_state: &ResponsesStreamRound,
) -> Vec<StreamedFunctionCall> {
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
pub(super) fn explicit_call_id_from_value(v: &Value) -> Option<String> {
    v.get("call_id")
        .or_else(|| v.pointer("/item/call_id"))
        .and_then(|x| x.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

pub(super) fn push_streamed_function_call(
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

pub(super) fn function_calls(output: &[ResponseOutputItem]) -> Vec<(String, String, String)> {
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

pub(super) fn extract_reasoning_summaries_from_output(output: &Value) -> Option<String> {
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

pub(super) fn function_calls_from_output(
    output: &[ResponseOutputItem],
) -> Vec<StreamedFunctionCall> {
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

pub(super) fn deliver_output_text_if_needed(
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

pub(super) fn ingest_stream_output_item(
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

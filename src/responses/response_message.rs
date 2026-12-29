use super::completion::image_detail_to_api;
use super::tool::can_chain_tool_input;
use super::types::{FastResponsesDelta, ResponsesStreamRound};
use super::*;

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

pub(super) fn message_content_to_response_value(content: &MessageContent) -> Option<Value> {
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

pub(super) fn content_parts_to_response_parts(parts: &[ContentPart]) -> Vec<Value> {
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

/// Build the next Responses `input`: chain tool outputs only when `previous_response_id`
/// is usable; otherwise send full sanitized history.
pub(super) fn next_response_input(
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

pub(super) fn responses_round_tools_started(state: &ResponsesStreamRound) -> bool {
    !state.function_calls.is_empty() || !state.chat_tool_dispatch.finish_remaining().is_empty()
}

pub(super) fn should_retry_responses_stalled_round(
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

pub(super) fn parse_response_output_items(output: &Value) -> Vec<ResponseOutputItem> {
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

pub(super) fn try_apply_fast_responses_delta(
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

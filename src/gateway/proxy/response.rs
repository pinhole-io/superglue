use super::chat_preflight::chat_error_to_gateway;
use super::types::{ChatUsageEnvelope, CountWriter, ResponsesUsageEnvelope};
use super::*;

pub(super) fn sync_responses_effort(body: &mut GatewayResponsesBody, effort: Option<&str>) {
    let Some(effort) = effort else {
        return;
    };
    let slot = body
        .extra
        .entry("reasoning".to_string())
        .or_insert_with(|| json!({}));
    if let Some(object) = slot.as_object_mut() {
        object.insert("effort".to_string(), json!(effort));
    } else {
        *slot = json!({ "effort": effort });
    }
}

pub(crate) fn serialized_json_len<T: serde::Serialize>(value: &T) -> usize {
    let mut writer = CountWriter(0);
    if serde_json::to_writer(&mut writer, value).is_ok() {
        writer.0
    } else {
        0
    }
}

pub(super) fn responses_prompt_chars(body: &GatewayResponsesBody) -> usize {
    let input_chars = match &body.input {
        Value::String(text) => text.len(),
        other => serialized_json_len(other),
    };
    input_chars + body.instructions.as_ref().map_or(0, String::len)
}

pub(super) fn responses_max_completion(body: &GatewayResponsesBody) -> Option<u32> {
    ["max_output_tokens", "max_completion_tokens"]
        .into_iter()
        .find_map(|key| {
            body.extra
                .get(key)
                .and_then(Value::as_u64)
                .and_then(|value| u32::try_from(value).ok())
        })
}

pub(super) fn hold_estimate(
    model: &str,
    prompt_chars: usize,
    max_completion_tokens: Option<u32>,
) -> f64 {
    if proxy_provider::is_proxy_model(model) {
        return 0.0;
    }
    estimate_hold_usd(model, prompt_chars, max_completion_tokens)
}

pub(super) fn response_error_to_gateway(err: ResponseError) -> GatewayError {
    chat_error_to_gateway(err.into())
}

pub(super) fn chat_options_from_responses(
    body: &GatewayResponsesBody,
    request_id: &str,
) -> ChatOptions {
    let mut options = ChatOptions {
        base_url: "https://api.openai.com".into(),
        api_key: SecretString::from(String::new()),
        model: body.model.clone(),
        max_tool_rounds: 0,
        system_prompt: body.instructions.clone(),
        ..ChatOptions::default()
    };
    options.request_id = Some(request_id.to_string());
    let mut extra = body.extra.clone();
    if let Some(reasoning) = extra.remove("reasoning") {
        if let Some(effort) = reasoning.get("effort").and_then(|e| e.as_str()) {
            options.reasoning_effort = Some(effort.to_string());
        }
        if let Some(summary) = reasoning.get("summary").and_then(|s| s.as_str())
            && let Some(level) = crate::chat::reasoning::ReasoningSummaryLevel::parse_str(summary)
        {
            options.reasoning_summary = level;
        }
    }
    if !extra.is_empty() {
        options.extra_json = Some(Value::Object(
            extra
                .into_iter()
                .collect::<serde_json::Map<String, Value>>(),
        ));
    }
    options
}

pub(super) fn apply_reasoning_cap(options: &mut ChatOptions, auth: &AuthContext) {
    if auth.is_master {
        return;
    }
    let Some(max) = auth.max_reasoning_effort.as_deref() else {
        return;
    };
    if let Some(ref effort) = options.reasoning_effort
        && let Some(clamped) = crate::chat::reasoning::clamp_reasoning_effort_str(effort, max)
    {
        options.reasoning_effort = Some(clamped);
    }
}

pub(super) fn messages_from_responses_input(input: &Value) -> Vec<ChatMessage> {
    if let Some(text) = input.as_str() {
        return vec![ChatMessage::text("user", text)];
    }
    if let Some(items) = input.as_array() {
        let mut messages = Vec::new();
        for item in items {
            let Some(typ) = item.get("type").and_then(|t| t.as_str()) else {
                continue;
            };
            if typ == "message" {
                let role = item.get("role").and_then(|r| r.as_str()).unwrap_or("user");
                let content = item.get("content").map(|c| {
                    if let Some(s) = c.as_str() {
                        s.to_string()
                    } else {
                        c.to_string()
                    }
                });
                if let Some(text) = content {
                    messages.push(ChatMessage::text(role, text));
                }
            }
        }
        if !messages.is_empty() {
            return messages;
        }
    }
    vec![ChatMessage::text("user", input.to_string())]
}

pub(super) fn responses_body_value(body: GatewayResponsesBody) -> Value {
    let GatewayResponsesBody {
        model,
        input,
        instructions,
        stream,
        extra,
        user: _,
    } = body;
    let mut map = serde_json::Map::new();
    map.insert("model".into(), json!(model));
    map.insert("input".into(), input);
    if let Some(instructions) = instructions {
        map.insert("instructions".into(), json!(instructions));
    }
    if stream.unwrap_or(false) {
        map.insert("stream".into(), json!(true));
    }
    for (k, v) in extra {
        map.insert(k, v);
    }
    Value::Object(map)
}

pub(super) fn usage_from_responses_json(u: &Value) -> proto::Usage {
    let input = u.get("input_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
    let output = u.get("output_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
    let total = u
        .get("total_tokens")
        .and_then(|x| x.as_u64())
        .unwrap_or(u64::from(input) + u64::from(output)) as u32;
    let cached = crate::usage::cached_tokens_from_usage_json(u);
    let mut usage = crate::usage::usage_from_breakdown(crate::usage::UsageBreakdown {
        prompt_tokens: input,
        completion_tokens: output,
        total_tokens: Some(total),
        cached_tokens: cached,
        reasoning_tokens: None,
    });
    usage.cost_usd = crate::costing::billed_cost_usd_from_usage_json(u);
    usage
}

pub(super) fn usage_from_chat_response_bytes(bytes: &[u8]) -> Option<ExtractedUsage> {
    let envelope: ChatUsageEnvelope = serde_json::from_slice(bytes).ok()?;
    let usage = envelope.usage?;
    let generation_id = envelope.id.filter(|id| !id.is_empty());
    Some(ExtractedUsage {
        usage: usage_from_compat(&usage),
        generation_id,
    })
}

pub(super) fn usage_from_responses_bytes(bytes: &[u8]) -> Option<(proto::Usage, Option<String>)> {
    let envelope: ResponsesUsageEnvelope = serde_json::from_slice(bytes).ok()?;
    let usage = envelope.usage.as_ref().map(usage_from_responses_json)?;
    let generation_id = envelope.id.filter(|id| !id.is_empty());
    Some((usage, generation_id))
}

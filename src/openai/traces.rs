//! Provider reasoning traces stored on [`ChatMessage::provider_blocks`].
//!
//! OpenAI-compatible requests replay the native fields and omit `provider_blocks`.
//! Anthropic replays its own content blocks. Responses replays raw `reasoning` items.

use std::collections::BTreeMap;

use serde_json::{Map, Value, json};

use super::{ChatMessage, DeltaMessage, text_from_reasoning_value};

const OPENAI_REASONING: &str = "openai_reasoning";

/// Accumulated OpenAI-compatible reasoning for one assistant turn.
#[derive(Debug, Default, Clone)]
pub struct ReasoningTrace {
    reasoning_content: String,
    reasoning: String,
    /// Full `reasoning` object from a non-stream message, when it is not plain text.
    reasoning_object: Option<Value>,
    details: Vec<Value>,
}

impl ReasoningTrace {
    /// Fold one streaming delta into the trace.
    pub fn observe_delta(&mut self, delta: &DeltaMessage) {
        if let Some(text) = delta.reasoning_content.as_deref() {
            append_piece(&mut self.reasoning_content, text);
        }
        if let Some(value) = &delta.reasoning {
            match value {
                Value::String(text) => append_piece(&mut self.reasoning, text),
                other => {
                    if let Some(text) = text_from_reasoning_value(other) {
                        append_piece(&mut self.reasoning, &text);
                    }
                }
            }
        }
        if let Some(details) = &delta.reasoning_details {
            for detail in details {
                merge_detail(&mut self.details, detail);
            }
        }
    }

    /// Take the reasoning fields from a completed chat message object.
    pub fn observe_message(&mut self, message: &Value) {
        if let Some(text) = message.get("reasoning_content").and_then(Value::as_str) {
            self.reasoning_content = text.to_string();
        }
        if let Some(value) = message.get("reasoning") {
            match value {
                Value::String(text) => {
                    self.reasoning = text.clone();
                    self.reasoning_object = None;
                }
                Value::Object(_) => {
                    self.reasoning_object = Some(value.clone());
                    self.reasoning.clear();
                }
                _ => {}
            }
        }
        if let Some(details) = message.get("reasoning_details").and_then(Value::as_array) {
            self.details = details.clone();
        }
    }

    /// One `openai_reasoning` block, or `None` when the turn had no trace.
    #[must_use]
    pub fn to_provider_blocks(&self) -> Option<Vec<Value>> {
        let mut block = Map::new();
        block.insert("type".to_string(), json!(OPENAI_REASONING));
        if !self.reasoning_content.is_empty() {
            block.insert(
                "reasoning_content".to_string(),
                json!(self.reasoning_content),
            );
        }
        if let Some(object) = &self.reasoning_object {
            block.insert("reasoning".to_string(), object.clone());
        } else if !self.reasoning.is_empty() {
            block.insert("reasoning".to_string(), json!(self.reasoning));
        }
        if !self.details.is_empty() {
            block.insert(
                "reasoning_details".to_string(),
                Value::Array(self.details.clone()),
            );
        }
        if block.len() == 1 {
            None
        } else {
            Some(vec![Value::Object(block)])
        }
    }
}

/// Reasoning trace from a non-stream chat completion body.
#[must_use]
pub fn provider_blocks_from_chat_json(json: &Value) -> Option<Vec<Value>> {
    let message = json.pointer("/choices/0/message")?;
    let mut trace = ReasoningTrace::default();
    trace.observe_message(message);
    trace.to_provider_blocks()
}

/// Chat messages for an OpenAI-compatible request.
///
/// `provider_blocks` stays off the wire. Native reasoning fields are copied on.
#[must_use]
pub fn openai_wire_messages(messages: &[ChatMessage]) -> Vec<Value> {
    messages.iter().map(openai_wire_message).collect()
}

fn openai_wire_message(message: &ChatMessage) -> Value {
    let blocks = message.provider_blocks.clone();
    let mut wire = message.clone();
    wire.provider_blocks = None;
    let mut value = serde_json::to_value(&wire).expect("ChatMessage serializes");
    if let Some(blocks) = blocks.as_deref() {
        lift_openai_reasoning(&mut value, blocks);
    }
    value
}

fn lift_openai_reasoning(value: &mut Value, blocks: &[Value]) {
    let Some(obj) = value.as_object_mut() else {
        return;
    };
    for block in blocks {
        if block.get("type").and_then(Value::as_str) != Some(OPENAI_REASONING) {
            continue;
        }
        copy_reasoning_field(obj, block, "reasoning_content");
        copy_reasoning_field(obj, block, "reasoning");
        copy_reasoning_field(obj, block, "reasoning_details");
    }
}

fn copy_reasoning_field(obj: &mut Map<String, Value>, block: &Value, key: &str) {
    let Some(field) = block.get(key) else {
        return;
    };
    let empty = match field {
        Value::String(text) => text.is_empty(),
        Value::Array(items) => items.is_empty(),
        Value::Null => true,
        _ => false,
    };
    if !empty {
        obj.insert(key.to_string(), field.clone());
    }
}

/// Anthropic content blocks. OpenAI and Responses traces are left out.
#[must_use]
pub fn anthropic_content_blocks(blocks: &[Value]) -> Vec<Value> {
    blocks
        .iter()
        .filter(|block| {
            matches!(
                block.get("type").and_then(Value::as_str),
                Some("thinking" | "redacted_thinking" | "text" | "tool_use" | "image" | "document")
            )
        })
        .cloned()
        .collect()
}

/// Responses `reasoning` items stored on an assistant message.
#[must_use]
pub fn responses_reasoning_items(blocks: &[Value]) -> Vec<Value> {
    blocks
        .iter()
        .filter(|block| block.get("type").and_then(Value::as_str) == Some("reasoning"))
        .cloned()
        .collect()
}

/// Reasoning items from a Responses `output` array.
#[must_use]
pub fn reasoning_items_from_output(output: &Value) -> Option<Vec<Value>> {
    let items = responses_reasoning_items(output.as_array()?);
    if items.is_empty() { None } else { Some(items) }
}

fn append_piece(buf: &mut String, piece: &str) {
    if !piece.is_empty() {
        buf.push_str(piece);
    }
}

fn merge_detail(details: &mut Vec<Value>, incoming: &Value) {
    if incoming.is_null() {
        return;
    }
    if let Some(index) = incoming.get("index").and_then(Value::as_u64)
        && let Some(existing) = details
            .iter_mut()
            .find(|detail| detail.get("index").and_then(Value::as_u64) == Some(index))
    {
        merge_detail_fields(existing, incoming);
        return;
    }
    if let Some(id) = incoming.get("id").and_then(Value::as_str)
        && let Some(existing) = details
            .iter_mut()
            .find(|detail| detail.get("id").and_then(Value::as_str) == Some(id))
    {
        merge_detail_fields(existing, incoming);
        return;
    }
    details.push(incoming.clone());
}

fn merge_detail_fields(existing: &mut Value, incoming: &Value) {
    let Some(incoming_obj) = incoming.as_object() else {
        *existing = incoming.clone();
        return;
    };
    if !existing.is_object() {
        *existing = incoming.clone();
        return;
    }
    let mut text_updates = BTreeMap::new();
    for (key, value) in incoming_obj {
        if (key == "text" || key == "summary")
            && let Some(piece) = value.as_str()
        {
            text_updates.insert(key.clone(), piece.to_string());
            continue;
        }
        if !value.is_null()
            && let Some(obj) = existing.as_object_mut()
        {
            obj.insert(key.clone(), value.clone());
        }
    }
    for (key, piece) in text_updates {
        merge_text_field(existing, &key, &piece);
    }
}

fn merge_text_field(existing: &mut Value, key: &str, incoming: &str) {
    if incoming.is_empty() {
        return;
    }
    let Some(obj) = existing.as_object_mut() else {
        return;
    };
    match obj.get(key).and_then(Value::as_str) {
        Some(prev) if incoming.starts_with(prev) => {
            obj.insert(key.to_string(), Value::String(incoming.to_string()));
        }
        Some(prev) => {
            let mut joined = prev.to_string();
            joined.push_str(incoming);
            obj.insert(key.to_string(), Value::String(joined));
        }
        None => {
            obj.insert(key.to_string(), Value::String(incoming.to_string()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{ChatMessage, MessageContent};
    use super::*;
    use serde_json::json;

    fn delta(
        reasoning_content: Option<&str>,
        reasoning: Option<Value>,
        details: Option<Vec<Value>>,
    ) -> DeltaMessage {
        DeltaMessage {
            role: None,
            content: None,
            reasoning,
            reasoning_content: reasoning_content.map(str::to_string),
            reasoning_details: details,
            tool_calls: None,
            refusal: None,
        }
    }

    #[test]
    fn deltas_keep_native_fields_and_encrypted_details() {
        let mut trace = ReasoningTrace::default();
        trace.observe_delta(&delta(Some("think "), None, None));
        trace.observe_delta(&delta(Some("more"), None, None));
        trace.observe_delta(&delta(
            None,
            None,
            Some(vec![
                json!({"index": 0, "type": "reasoning.text", "text": "ab"}),
            ]),
        ));
        trace.observe_delta(&delta(
            None,
            None,
            Some(vec![
                json!({"index": 0, "type": "reasoning.text", "text": "c"}),
            ]),
        ));
        trace.observe_delta(&delta(
            None,
            None,
            Some(vec![
                json!({"type": "reasoning.encrypted", "data": "sig", "id": "e1"}),
            ]),
        ));
        let blocks = trace.to_provider_blocks().expect("trace");
        assert_eq!(blocks[0]["reasoning_content"], "think more");
        assert_eq!(blocks[0]["reasoning_details"][0]["text"], "abc");
        assert_eq!(blocks[0]["reasoning_details"][1]["data"], "sig");
    }

    #[test]
    fn wire_omits_provider_blocks_and_replays_native_fields() {
        let message = ChatMessage {
            role: "assistant".into(),
            content: Some(MessageContent::Text("answer".into())),
            tool_calls: None,
            tool_call_id: None,
            name: None,
            refusal: None,
            provider_blocks: Some(vec![
                json!({"type": "thinking", "thinking": "secret", "signature": "sig"}),
                json!({
                    "type": "openai_reasoning",
                    "reasoning_content": "chain",
                    "reasoning_details": [{"type": "reasoning.encrypted", "data": "blob"}]
                }),
            ]),
        };
        let wire = openai_wire_messages(&[message]);
        assert!(wire[0].get("provider_blocks").is_none());
        assert!(wire[0].get("thinking").is_none());
        assert_eq!(wire[0]["reasoning_content"], "chain");
        assert_eq!(wire[0]["reasoning_details"][0]["data"], "blob");
        assert_eq!(wire[0]["content"], "answer");
    }

    #[test]
    fn chat_json_keeps_reasoning_object() {
        let json = json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "ok",
                    "reasoning": {"signature": "abc", "content": "why"}
                }
            }]
        });
        let blocks = provider_blocks_from_chat_json(&json).expect("blocks");
        assert_eq!(blocks[0]["reasoning"]["signature"], "abc");
        assert!(blocks[0].get("reasoning_content").is_none());
    }
}

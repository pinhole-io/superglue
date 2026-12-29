//! Provider reasoning traces stored on [`ChatMessage::provider_blocks`].
//!
//! OpenAI-compatible requests replay the native fields and omit `provider_blocks`.
//! Anthropic replays its own content blocks. Responses replays raw `reasoning` items.

use serde::Serialize;
use serde_json::{Map, Value, json};

use super::{ChatMessage, DeltaMessage, MessageContent, ToolCall, text_from_reasoning_value};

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

    /// Fold borrowed plain-text reasoning delta fields into the trace.
    pub(crate) fn observe_text_fields(
        &mut self,
        reasoning_content: Option<&str>,
        reasoning: Option<&str>,
    ) {
        if let Some(text) = reasoning_content {
            append_piece(&mut self.reasoning_content, text);
        }
        if let Some(text) = reasoning {
            append_piece(&mut self.reasoning, text);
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

    /// Take typed reasoning fields from a completed chat message without building a full DOM.
    pub(crate) fn observe_message_fields(
        &mut self,
        reasoning_content: Option<String>,
        reasoning: Option<Value>,
        reasoning_details: Option<Vec<Value>>,
    ) {
        if let Some(text) = reasoning_content {
            self.reasoning_content = text;
        }
        if let Some(value) = reasoning {
            match value {
                Value::String(text) => {
                    self.reasoning = text;
                    self.reasoning_object = None;
                }
                Value::Object(_) => {
                    self.reasoning_object = Some(value);
                    self.reasoning.clear();
                }
                _ => {}
            }
        }
        if let Some(details) = reasoning_details {
            self.details = details;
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

/// Borrowed OpenAI-compatible wire view of a [`ChatMessage`] without cloning.
#[derive(Serialize)]
pub(crate) struct OpenAiWireMessage<'a> {
    role: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<&'a MessageContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<&'a Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    refusal: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_details: Option<&'a Value>,
}

fn non_empty_reasoning_field<'a>(block: &'a Value, key: &str) -> Option<&'a Value> {
    let field = block.get(key)?;
    let empty = match field {
        Value::String(text) => text.is_empty(),
        Value::Array(items) => items.is_empty(),
        Value::Null => true,
        _ => false,
    };
    (!empty).then_some(field)
}

#[must_use]
pub(crate) fn openai_wire_messages_ref(messages: &[ChatMessage]) -> Vec<OpenAiWireMessage<'_>> {
    messages
        .iter()
        .map(|message| {
            let mut reasoning_content = None;
            let mut reasoning = None;
            let mut reasoning_details = None;
            if let Some(blocks) = message.provider_blocks.as_deref() {
                for block in blocks {
                    if block.get("type").and_then(Value::as_str) != Some(OPENAI_REASONING) {
                        continue;
                    }
                    if let Some(v) = non_empty_reasoning_field(block, "reasoning_content") {
                        reasoning_content = Some(v);
                    }
                    if let Some(v) = non_empty_reasoning_field(block, "reasoning") {
                        reasoning = Some(v);
                    }
                    if let Some(v) = non_empty_reasoning_field(block, "reasoning_details") {
                        reasoning_details = Some(v);
                    }
                }
            }
            OpenAiWireMessage {
                role: &message.role,
                content: message.content.as_ref(),
                tool_calls: message.tool_calls.as_ref(),
                tool_call_id: message.tool_call_id.as_deref(),
                name: message.name.as_deref(),
                refusal: message.refusal.as_deref(),
                reasoning_content,
                reasoning,
                reasoning_details,
            }
        })
        .collect()
}

/// Chat messages for an OpenAI-compatible request.
///
/// `provider_blocks` stays off the wire. Native reasoning fields are copied on.
#[must_use]
#[cfg(test)]
pub fn openai_wire_messages(messages: &[ChatMessage]) -> Vec<Value> {
    use crate::fixture::Fixture as _;

    openai_wire_messages_ref(messages)
        .iter()
        .map(|wire| serde_json::to_value(wire).or_fail_with("OpenAiWireMessage serializes"))
        .collect()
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
    let Some(existing_obj) = existing.as_object_mut() else {
        *existing = incoming.clone();
        return;
    };
    for (key, value) in incoming_obj {
        if (key == "text" || key == "summary")
            && let Some(piece) = value.as_str()
        {
            merge_text_field_map(existing_obj, key, piece);
            continue;
        }
        if !value.is_null() {
            if let Some(slot) = existing_obj.get_mut(key) {
                *slot = value.clone();
            } else {
                existing_obj.insert(key.clone(), value.clone());
            }
        }
    }
}

fn merge_text_field_map(obj: &mut Map<String, Value>, key: &str, incoming: &str) {
    if incoming.is_empty() {
        return;
    }
    if let Some(Value::String(prev)) = obj.get_mut(key) {
        if incoming.starts_with(prev.as_str()) {
            prev.clear();
            prev.push_str(incoming);
        } else {
            prev.push_str(incoming);
        }
        return;
    }
    obj.insert(key.to_string(), Value::String(incoming.to_string()));
}

#[cfg(test)]
mod tests {
    use super::super::{ChatMessage, MessageContent};
    use super::*;
    use serde_json::json;

    use crate::fixture::Fixture as _;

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
        let blocks = trace.to_provider_blocks().or_fail_with("trace");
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
        let blocks = provider_blocks_from_chat_json(&json).or_fail_with("blocks");
        assert_eq!(blocks[0]["reasoning"]["signature"], "abc");
        assert!(blocks[0].get("reasoning_content").is_none());
    }
}

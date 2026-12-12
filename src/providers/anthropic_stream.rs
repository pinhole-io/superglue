//! Anthropic Messages API SSE event accumulation.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::openai::{FunctionCall, ToolCall};
use crate::proto;

/// Maximum accumulated tool-argument JSON per stream block.
pub const PARTIAL_JSON_MAX: usize = 1024 * 1024;

#[derive(Debug, Default)]
pub struct AnthropicStreamAccumulator {
    /// Joined thinking text for callers that only need the display string.
    thinking: String,
    blocks: BTreeMap<u32, StreamBlock>,
    finish_reason: Option<String>,
    usage: Option<proto::Usage>,
}

#[derive(Debug)]
enum StreamBlock {
    Text(String),
    Thinking { thinking: String, signature: String },
    Redacted { data: String },
    Tool(PartialToolBlock),
}

#[derive(Debug, Default)]
struct PartialToolBlock {
    id: String,
    name: String,
    partial_json: String,
}

/// Kind of streamed Anthropic content delta.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnthropicStreamDelta {
    Text(String),
    Thinking(String),
}

impl AnthropicStreamAccumulator {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn apply_sse_data(
        &mut self,
        data: &str,
    ) -> Result<Option<AnthropicStreamDelta>, serde_json::Error> {
        if data == "[DONE]" {
            return Ok(None);
        }
        let v: Value = serde_json::from_str(data)?;
        let event_type = v.get("type").and_then(|t| t.as_str()).unwrap_or_default();
        match event_type {
            "message_start" => {
                if let Some(u) = v.get("message").and_then(|m| m.get("usage")) {
                    self.usage = super::anthropic::usage_from_anthropic_json(u);
                }
            }
            "content_block_start" => {
                let index = v.get("index").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
                let block = v.get("content_block");
                self.start_block(index, block);
            }
            "content_block_delta" => {
                let index = v.get("index").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
                let delta = v.get("delta");
                let delta_type = delta
                    .and_then(|d| d.get("type"))
                    .and_then(|t| t.as_str())
                    .unwrap_or_default();
                if delta_type == "text_delta"
                    && let Some(t) = delta.and_then(|d| d.get("text")).and_then(|x| x.as_str())
                {
                    self.push_text(index, t);
                    return Ok(Some(AnthropicStreamDelta::Text(t.to_string())));
                } else if delta_type == "thinking_delta"
                    && let Some(t) = delta
                        .and_then(|d| d.get("thinking"))
                        .and_then(|x| x.as_str())
                {
                    self.push_thinking(index, t);
                    return Ok(Some(AnthropicStreamDelta::Thinking(t.to_string())));
                } else if delta_type == "signature_delta"
                    && let Some(sig) = delta
                        .and_then(|d| d.get("signature"))
                        .and_then(|x| x.as_str())
                {
                    self.push_signature(index, sig);
                } else if delta_type == "input_json_delta"
                    && let Some(p) = delta
                        .and_then(|d| d.get("partial_json"))
                        .and_then(|x| x.as_str())
                {
                    self.push_tool_json(index, p);
                }
            }
            "message_delta" => {
                if let Some(sr) = v
                    .get("delta")
                    .and_then(|d| d.get("stop_reason"))
                    .and_then(|x| x.as_str())
                {
                    self.finish_reason = Some(sr.to_string());
                }
                if let Some(u) = v.get("usage") {
                    self.usage = super::anthropic::usage_from_anthropic_json(u);
                }
            }
            _ => {}
        }
        Ok(None)
    }

    /// True when this SSE frame ends the message, so readers can stop instead of
    /// waiting for the provider to close the connection.
    #[must_use]
    pub fn is_terminal_sse_data(data: &str) -> bool {
        if data == "[DONE]" {
            return true;
        }
        if !data.contains("message_stop") {
            return false;
        }
        serde_json::from_str::<Value>(data)
            .ok()
            .and_then(|v| {
                v.get("type")
                    .and_then(|t| t.as_str())
                    .map(|t| t == "message_stop")
            })
            .unwrap_or(false)
    }

    /// Update usage from Anthropic SSE data without accumulating content.
    pub fn apply_usage_from_sse_data(
        usage: &mut Option<proto::Usage>,
        data: &str,
    ) -> Result<(), serde_json::Error> {
        if data == "[DONE]" || !data.contains("usage") {
            return Ok(());
        }
        let v: Value = serde_json::from_str(data)?;
        let event_type = v.get("type").and_then(|t| t.as_str()).unwrap_or_default();
        match event_type {
            "message_start" => {
                if let Some(u) = v.get("message").and_then(|m| m.get("usage")) {
                    *usage = super::anthropic::usage_from_anthropic_json(u);
                }
            }
            "message_delta" => {
                if let Some(u) = v.get("usage") {
                    *usage = super::anthropic::usage_from_anthropic_json(u);
                }
            }
            _ => {}
        }
        Ok(())
    }

    #[must_use]
    pub fn thinking_text(&self) -> &str {
        &self.thinking
    }

    fn start_block(&mut self, index: u32, block: Option<&Value>) {
        let block_type = block
            .and_then(|b| b.get("type"))
            .and_then(|t| t.as_str())
            .unwrap_or_default();
        match block_type {
            "tool_use" => {
                let entry = PartialToolBlock {
                    id: block
                        .and_then(|b| b.get("id"))
                        .and_then(|x| x.as_str())
                        .unwrap_or_default()
                        .to_string(),
                    name: block
                        .and_then(|b| b.get("name"))
                        .and_then(|x| x.as_str())
                        .unwrap_or_default()
                        .to_string(),
                    ..Default::default()
                };
                self.blocks.insert(index, StreamBlock::Tool(entry));
            }
            "thinking" => {
                let thinking = block
                    .and_then(|b| b.get("thinking"))
                    .and_then(|x| x.as_str())
                    .unwrap_or_default()
                    .to_string();
                let signature = block
                    .and_then(|b| b.get("signature"))
                    .and_then(|x| x.as_str())
                    .unwrap_or_default()
                    .to_string();
                if !thinking.is_empty() {
                    self.thinking.push_str(&thinking);
                }
                self.blocks.insert(
                    index,
                    StreamBlock::Thinking {
                        thinking,
                        signature,
                    },
                );
            }
            "redacted_thinking" => {
                let data = block
                    .and_then(|b| b.get("data"))
                    .and_then(|x| x.as_str())
                    .unwrap_or_default()
                    .to_string();
                self.blocks.insert(index, StreamBlock::Redacted { data });
            }
            "text" => {
                let text = block
                    .and_then(|b| b.get("text"))
                    .and_then(|x| x.as_str())
                    .unwrap_or_default()
                    .to_string();
                self.blocks.insert(index, StreamBlock::Text(text));
            }
            _ => {}
        }
    }

    fn push_text(&mut self, index: u32, text: &str) {
        match self.blocks.get_mut(&index) {
            Some(StreamBlock::Text(buf)) => buf.push_str(text),
            _ => {
                self.blocks
                    .insert(index, StreamBlock::Text(text.to_string()));
            }
        }
    }

    fn push_thinking(&mut self, index: u32, text: &str) {
        self.thinking.push_str(text);
        match self.blocks.get_mut(&index) {
            Some(StreamBlock::Thinking { thinking, .. }) => thinking.push_str(text),
            _ => {
                self.blocks.insert(
                    index,
                    StreamBlock::Thinking {
                        thinking: text.to_string(),
                        signature: String::new(),
                    },
                );
            }
        }
    }

    fn push_signature(&mut self, index: u32, signature: &str) {
        match self.blocks.get_mut(&index) {
            Some(StreamBlock::Thinking { signature: buf, .. }) => buf.push_str(signature),
            _ => {
                self.blocks.insert(
                    index,
                    StreamBlock::Thinking {
                        thinking: String::new(),
                        signature: signature.to_string(),
                    },
                );
            }
        }
    }

    fn push_tool_json(&mut self, index: u32, partial: &str) {
        let entry = match self.blocks.entry(index) {
            std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(StreamBlock::Tool(PartialToolBlock::default()))
            }
        };
        let StreamBlock::Tool(tool) = entry else {
            return;
        };
        if tool.partial_json.len() + partial.len() <= PARTIAL_JSON_MAX {
            tool.partial_json.push_str(partial);
        }
    }

    #[must_use]
    pub fn into_round_outcome(self) -> super::adapter::StreamRoundOutcome {
        let mut tool_calls = Vec::new();
        let mut provider_blocks = Vec::new();
        let mut text = String::new();
        for block in self.blocks.into_values() {
            match block {
                StreamBlock::Text(part) => {
                    if part.is_empty() {
                        continue;
                    }
                    text.push_str(&part);
                    provider_blocks.push(serde_json::json!({"type": "text", "text": part}));
                }
                StreamBlock::Thinking {
                    thinking,
                    signature,
                } => {
                    if thinking.is_empty() && signature.is_empty() {
                        continue;
                    }
                    let mut value = serde_json::json!({"type": "thinking", "thinking": thinking});
                    if !signature.is_empty() {
                        value["signature"] = serde_json::json!(signature);
                    }
                    provider_blocks.push(value);
                }
                StreamBlock::Redacted { data } => {
                    if data.is_empty() {
                        continue;
                    }
                    provider_blocks
                        .push(serde_json::json!({"type": "redacted_thinking", "data": data}));
                }
                StreamBlock::Tool(tool) => {
                    tool_calls.push(ToolCall {
                        id: tool.id.clone(),
                        kind: "function".to_string(),
                        function: FunctionCall {
                            name: tool.name.clone(),
                            arguments: tool.partial_json.clone(),
                        },
                    });
                    let input: Value = serde_json::from_str(&tool.partial_json)
                        .unwrap_or_else(|_| serde_json::json!({}));
                    provider_blocks.push(serde_json::json!({
                        "type": "tool_use",
                        "id": tool.id,
                        "name": tool.name,
                        "input": input,
                    }));
                }
            }
        }
        let finish_reason = if !tool_calls.is_empty() {
            Some("tool_calls".to_string())
        } else {
            self.finish_reason.map(|sr| {
                if sr == "tool_use" {
                    "tool_calls".to_string()
                } else {
                    "stop".to_string()
                }
            })
        };
        super::adapter::StreamRoundOutcome {
            content: text,
            tool_calls,
            finish_reason,
            usage: self.usage,
            provider_blocks: if provider_blocks.is_empty() {
                None
            } else {
                Some(provider_blocks)
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_thinking_keeps_each_signature_and_redacted_block() {
        let mut acc = AnthropicStreamAccumulator::new();
        for event in [
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}"#,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"first"}}"#,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig-a"}}"#,
            r#"{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"echo"}}"#,
            r#"{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"x\":1}"}}"#,
            r#"{"type":"content_block_start","index":2,"content_block":{"type":"redacted_thinking","data":"redacted"}}"#,
            r#"{"type":"content_block_start","index":3,"content_block":{"type":"thinking","thinking":""}}"#,
            r#"{"type":"content_block_delta","index":3,"delta":{"type":"thinking_delta","thinking":"second"}}"#,
            r#"{"type":"content_block_delta","index":3,"delta":{"type":"signature_delta","signature":"sig-b"}}"#,
            r#"{"type":"content_block_start","index":4,"content_block":{"type":"text","text":""}}"#,
            r#"{"type":"content_block_delta","index":4,"delta":{"type":"text_delta","text":"done"}}"#,
        ] {
            acc.apply_sse_data(event).unwrap();
        }
        let outcome = acc.into_round_outcome();
        let blocks = outcome.provider_blocks.expect("blocks");
        assert_eq!(blocks[0]["thinking"], "first");
        assert_eq!(blocks[0]["signature"], "sig-a");
        assert_eq!(blocks[1]["type"], "tool_use");
        assert_eq!(blocks[2]["type"], "redacted_thinking");
        assert_eq!(blocks[2]["data"], "redacted");
        assert_eq!(blocks[3]["thinking"], "second");
        assert_eq!(blocks[3]["signature"], "sig-b");
        assert_eq!(blocks[4]["text"], "done");
        assert_eq!(outcome.content, "done");
        assert_eq!(outcome.tool_calls.len(), 1);
    }
}

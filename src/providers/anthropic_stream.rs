//! Anthropic Messages API SSE event accumulation.

use std::borrow::Cow;
use std::collections::BTreeMap;

use serde::Deserialize;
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
    terminal: bool,
}

#[derive(Debug, Deserialize)]
struct AnthropicSseEvent<'a> {
    #[serde(borrow, rename = "type", default)]
    event_type: Cow<'a, str>,
    #[serde(default)]
    index: u32,
    #[serde(default)]
    message: Option<AnthropicSseMessage>,
    #[serde(borrow, default)]
    content_block: Option<AnthropicSseContentBlock<'a>>,
    #[serde(borrow, default)]
    delta: Option<AnthropicSseDelta<'a>>,
    #[serde(default)]
    usage: Option<AnthropicSseUsage>,
}

#[derive(Debug, Deserialize)]
struct AnthropicSseMessage {
    #[serde(default)]
    usage: Option<AnthropicSseUsage>,
}

#[derive(Debug, Deserialize)]
struct AnthropicSseUsage {
    #[serde(default)]
    input_tokens: Option<u32>,
    #[serde(default)]
    output_tokens: Option<u32>,
    #[serde(default)]
    cache_read_input_tokens: Option<u32>,
    #[serde(default)]
    cache_creation_input_tokens: Option<u32>,
}

impl AnthropicSseUsage {
    fn into_proto_usage(self) -> proto::Usage {
        crate::usage::usage_from_breakdown(crate::usage::UsageBreakdown {
            prompt_tokens: super::anthropic::full_input_tokens(
                self.input_tokens.unwrap_or(0),
                self.cache_read_input_tokens,
                self.cache_creation_input_tokens,
            ),
            completion_tokens: self.output_tokens.unwrap_or(0),
            total_tokens: None,
            cached_tokens: self.cache_read_input_tokens.filter(|&n| n > 0),
            reasoning_tokens: None,
        })
    }

    /// `message_delta` often carries only `output_tokens`, so keep the start counts.
    fn merge_into(self, start: Option<proto::Usage>) -> proto::Usage {
        let Some(start) = start else {
            return self.into_proto_usage();
        };
        let prompt_tokens = match self.input_tokens {
            Some(input) => super::anthropic::full_input_tokens(
                input,
                self.cache_read_input_tokens,
                self.cache_creation_input_tokens,
            )
            .max(start.prompt_tokens),
            None => start.prompt_tokens,
        };
        crate::usage::usage_from_breakdown(crate::usage::UsageBreakdown {
            prompt_tokens,
            completion_tokens: self.output_tokens.unwrap_or(start.completion_tokens),
            total_tokens: None,
            cached_tokens: self
                .cache_read_input_tokens
                .filter(|&n| n > 0)
                .or(start.cached_tokens),
            reasoning_tokens: None,
        })
    }
}

#[derive(Debug, Deserialize)]
struct AnthropicSseContentBlock<'a> {
    #[serde(borrow, rename = "type", default)]
    block_type: Cow<'a, str>,
    #[serde(borrow, default)]
    id: Cow<'a, str>,
    #[serde(borrow, default)]
    name: Cow<'a, str>,
    #[serde(borrow, default)]
    thinking: Cow<'a, str>,
    #[serde(borrow, default)]
    signature: Cow<'a, str>,
    #[serde(borrow, default)]
    data: Cow<'a, str>,
    #[serde(borrow, default)]
    text: Cow<'a, str>,
}

#[derive(Debug, Deserialize)]
struct AnthropicSseDelta<'a> {
    #[serde(borrow, rename = "type", default)]
    delta_type: Cow<'a, str>,
    #[serde(borrow, default)]
    text: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    thinking: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    signature: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    partial_json: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    stop_reason: Option<Cow<'a, str>>,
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
            self.terminal = true;
            return Ok(None);
        }
        let ev: AnthropicSseEvent<'_> = serde_json::from_str(data)?;
        match ev.event_type.as_ref() {
            "message_start" => {
                if let Some(u) = ev.message.and_then(|m| m.usage) {
                    self.usage = Some(u.into_proto_usage());
                }
            }
            "content_block_start" => {
                if let Some(block) = ev.content_block {
                    self.start_block_typed(ev.index, block);
                }
            }
            "content_block_delta" => {
                if let Some(delta) = ev.delta {
                    match delta.delta_type.as_ref() {
                        "text_delta" => {
                            if let Some(t) = delta.text {
                                self.push_text(ev.index, &t);
                                return Ok(Some(AnthropicStreamDelta::Text(t.into_owned())));
                            }
                        }
                        "thinking_delta" => {
                            if let Some(t) = delta.thinking {
                                self.push_thinking(ev.index, &t);
                                return Ok(Some(AnthropicStreamDelta::Thinking(t.into_owned())));
                            }
                        }
                        "signature_delta" => {
                            if let Some(sig) = delta.signature {
                                self.push_signature(ev.index, &sig);
                            }
                        }
                        "input_json_delta" => {
                            if let Some(p) = delta.partial_json {
                                self.push_tool_json(ev.index, &p);
                            }
                        }
                        _ => {}
                    }
                }
            }
            "message_delta" => {
                if let Some(sr) = ev.delta.and_then(|d| d.stop_reason) {
                    self.finish_reason = Some(sr.into_owned());
                }
                if let Some(u) = ev.usage {
                    self.usage = Some(u.merge_into(self.usage));
                }
            }
            "message_stop" => {
                self.terminal = true;
            }
            _ => {}
        }
        Ok(None)
    }

    #[must_use]
    pub fn is_terminal(&self) -> bool {
        self.terminal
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
        serde_json::from_str::<AnthropicSseEvent<'_>>(data)
            .map(|ev| ev.event_type == "message_stop")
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
        let ev: AnthropicSseEvent<'_> = serde_json::from_str(data)?;
        match ev.event_type.as_ref() {
            "message_start" => {
                if let Some(u) = ev.message.and_then(|m| m.usage) {
                    *usage = Some(u.into_proto_usage());
                }
            }
            "message_delta" => {
                if let Some(u) = ev.usage {
                    *usage = Some(u.merge_into(*usage));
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

    fn start_block_typed(&mut self, index: u32, block: AnthropicSseContentBlock<'_>) {
        match block.block_type.as_ref() {
            "tool_use" => {
                let entry = PartialToolBlock {
                    id: block.id.into_owned(),
                    name: block.name.into_owned(),
                    ..Default::default()
                };
                self.blocks.insert(index, StreamBlock::Tool(entry));
            }
            "thinking" => {
                let thinking = block.thinking.into_owned();
                let signature = block.signature.into_owned();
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
                self.blocks.insert(
                    index,
                    StreamBlock::Redacted {
                        data: block.data.into_owned(),
                    },
                );
            }
            "text" => {
                self.blocks
                    .insert(index, StreamBlock::Text(block.text.into_owned()));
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
        self.into_round_outcome_with_thinking().0
    }

    #[must_use]
    pub fn into_round_outcome_with_thinking(
        mut self,
    ) -> (super::adapter::StreamRoundOutcome, String) {
        let thinking = std::mem::take(&mut self.thinking);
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
                    let input: Value = serde_json::from_str(&tool.partial_json)
                        .unwrap_or_else(|_| serde_json::json!({}));
                    provider_blocks.push(serde_json::json!({
                        "type": "tool_use",
                        "id": tool.id.clone(),
                        "name": tool.name.clone(),
                        "input": input,
                    }));
                    tool_calls.push(ToolCall {
                        id: tool.id,
                        kind: "function".to_string(),
                        function: FunctionCall {
                            name: tool.name,
                            arguments: tool.partial_json,
                        },
                    });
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
        (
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
            },
            thinking,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::fixture::Fixture as _;

    #[test]
    fn message_delta_usage_merges_with_message_start() {
        let start = r#"{"type":"message_start","message":{"usage":{"input_tokens":10,"cache_read_input_tokens":80,"cache_creation_input_tokens":5,"output_tokens":1}}}"#;
        let delta = r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":7}}"#;
        let mut acc = AnthropicStreamAccumulator::new();
        let mut streamed = None;
        for frame in [start, delta] {
            acc.apply_sse_data(frame).or_fail();
            AnthropicStreamAccumulator::apply_usage_from_sse_data(&mut streamed, frame).or_fail();
        }
        for usage in [acc.into_round_outcome().usage, streamed] {
            let usage = usage.or_fail_with("usage");
            assert_eq!(usage.prompt_tokens, 95);
            assert_eq!(usage.cached_tokens, Some(80));
            assert_eq!(usage.completion_tokens, 7);
            assert_eq!(usage.total_tokens, 102);
        }
    }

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
            acc.apply_sse_data(event).or_fail();
        }
        let outcome = acc.into_round_outcome();
        let blocks = outcome.provider_blocks.or_fail_with("blocks");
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

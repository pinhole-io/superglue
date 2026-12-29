use super::block_system::{
    append_user_blocks, append_user_blocks_ref, caching_on, map_user_content, map_user_content_ref,
    should_cache_tools,
};
use super::*;

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum AnthropicContentBlock {
    Text {
        text: String,
    },
    Thinking {
        thinking: String,
        #[serde(default)]
        signature: Option<String>,
    },
    RedactedThinking {
        data: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
}

#[derive(Debug, Deserialize)]
pub(super) struct AnthropicUsage {
    pub(super) input_tokens: u32,
    pub(super) output_tokens: u32,
    #[serde(default)]
    pub(super) cache_creation_input_tokens: Option<u32>,
    #[serde(default)]
    pub(super) cache_read_input_tokens: Option<u32>,
}

pub(super) fn usage_from_anthropic(u: AnthropicUsage) -> crate::proto::Usage {
    crate::usage::usage_from_breakdown(crate::usage::UsageBreakdown {
        prompt_tokens: full_input_tokens(
            u.input_tokens,
            u.cache_read_input_tokens,
            u.cache_creation_input_tokens,
        ),
        completion_tokens: u.output_tokens,
        total_tokens: None,
        cached_tokens: u.cache_read_input_tokens.filter(|&n| n > 0),
        reasoning_tokens: None,
    })
}

/// Anthropic reports `input_tokens` without cache reads and writes.
pub(in super::super) fn full_input_tokens(
    input: u32,
    read: Option<u32>,
    written: Option<u32>,
) -> u32 {
    input
        .saturating_add(read.unwrap_or(0))
        .saturating_add(written.unwrap_or(0))
}

pub(super) struct CachePlan {
    pub(super) tools: bool,
    pub(super) message: bool,
}

impl CachePlan {
    pub(super) fn new(ctx: &ProviderRequestContext<'_>) -> Self {
        // A caller that sets the top-level breakpoint manages caching itself.
        let caller_managed = ctx
            .options
            .extra_json
            .as_ref()
            .is_some_and(|extra| extra.get("cache_control").is_some());
        Self {
            tools: should_cache_tools(ctx),
            message: caching_on(ctx.options) && !caller_managed,
        }
    }

    pub(super) fn system_budget(&self, cached_message: bool) -> usize {
        MAX_CACHE_BREAKPOINTS - usize::from(self.tools) - usize::from(cached_message)
    }
}

#[derive(Default)]
pub(super) struct PendingUserTurn<'a> {
    pub(super) tool_blocks: Vec<Value>,
    pub(super) user_messages: Vec<&'a ChatMessage>,
}

impl<'a> PendingUserTurn<'a> {
    pub(super) fn is_empty(&self) -> bool {
        self.tool_blocks.is_empty() && self.user_messages.is_empty()
    }

    pub(super) fn flush(&mut self, out: &mut Vec<Value>) {
        if self.is_empty() {
            return;
        }
        if self.tool_blocks.is_empty()
            && self.user_messages.len() == 1
            && let Some(msg) = self.user_messages.pop()
        {
            out.push(json!({
                "role": "user",
                "content": map_user_content(msg),
            }));
            return;
        }
        let mut blocks = std::mem::take(&mut self.tool_blocks);
        for msg in self.user_messages.drain(..) {
            append_user_blocks(&mut blocks, msg);
        }
        let content = if blocks.is_empty() {
            json!("")
        } else {
            Value::Array(blocks)
        };
        out.push(json!({
            "role": "user",
            "content": content,
        }));
    }
}

#[derive(Serialize)]
pub(super) struct AnthropicChatRequestRef<'a> {
    pub(super) model: &'a str,
    pub(super) max_tokens: u32,
    pub(super) messages: Vec<AnthropicMessageRef<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) system: Option<AnthropicSystemRef<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) tools: Option<Vec<AnthropicToolRef<'a>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) thinking: Option<AnthropicThinkingRef>,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub(super) extra_json: Option<&'a serde_json::Map<String, Value>>,
}

#[derive(Serialize)]
pub(super) struct AnthropicThinkingRef {
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    pub(super) budget_tokens: u32,
}

#[derive(Serialize)]
pub(in super::super) struct CacheControlRef {
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
}

#[derive(Serialize)]
#[serde(untagged)]
pub(super) enum AnthropicSystemRef<'a> {
    Text(Cow<'a, str>),
    Blocks(Vec<AnthropicSystemBlockRef<'a>>),
}

#[derive(Serialize)]
pub(super) struct AnthropicSystemBlockRef<'a> {
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    pub(super) text: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) cache_control: Option<CacheControlRef>,
}

#[derive(Serialize)]
pub(super) struct AnthropicToolRef<'a> {
    pub(super) name: &'a str,
    pub(super) description: &'a Option<String>,
    pub(super) input_schema: &'a Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) cache_control: Option<CacheControlRef>,
}

#[derive(Serialize)]
pub(super) struct AnthropicMessageRef<'a> {
    pub(super) role: &'static str,
    pub(super) content: AnthropicWireContentRef<'a>,
}

#[derive(Serialize)]
#[serde(untagged)]
pub(super) enum AnthropicWireContentRef<'a> {
    Text(&'a str),
    Blocks(Vec<AnthropicBlockRef<'a>>),
    Values(Vec<Value>),
    Marked(MarkedBlocksRef<'a>),
}

/// Blocks of one message, where block `index` carries a cache breakpoint.
pub(super) struct MarkedBlocksRef<'a> {
    pub(super) blocks: Vec<AnthropicBlockRef<'a>>,
    pub(super) index: usize,
}

#[derive(Serialize)]
pub(super) struct MarkedBlockRef<'b, 'a> {
    #[serde(flatten)]
    pub(super) block: &'b AnthropicBlockRef<'a>,
    pub(super) cache_control: CacheControlRef,
}

impl Serialize for MarkedBlocksRef<'_> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = s.serialize_seq(Some(self.blocks.len()))?;
        for (index, block) in self.blocks.iter().enumerate() {
            if index == self.index {
                seq.serialize_element(&MarkedBlockRef {
                    block,
                    cache_control: EPHEMERAL_CACHE_CONTROL,
                })?;
            } else {
                seq.serialize_element(block)?;
            }
        }
        seq.end()
    }
}

pub(super) struct RawObjectOrEmpty<'a>(pub(super) Option<&'a serde_json::value::RawValue>);

impl Serialize for RawObjectOrEmpty<'_> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            Some(raw) => raw.serialize(s),
            None => s.serialize_map(Some(0))?.end(),
        }
    }
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum AnthropicBlockRef<'a> {
    Text {
        text: Cow<'a, str>,
    },
    ToolUse {
        id: &'a str,
        name: &'a str,
        input: RawObjectOrEmpty<'a>,
    },
    ToolResult {
        tool_use_id: Option<&'a str>,
        content: &'a str,
    },
    Image {
        source: AnthropicSourceRef<'a>,
    },
    Document {
        source: AnthropicSourceRef<'a>,
    },
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum AnthropicSourceRef<'a> {
    Base64 { media_type: &'a str, data: &'a str },
    Url { url: &'a str },
}

#[derive(Default)]
pub(super) struct PendingUserTurnRef<'a> {
    pub(super) tool_blocks: Vec<AnthropicBlockRef<'a>>,
    pub(super) user_messages: Vec<&'a ChatMessage>,
}

impl<'a> PendingUserTurnRef<'a> {
    pub(super) fn is_empty(&self) -> bool {
        self.tool_blocks.is_empty() && self.user_messages.is_empty()
    }

    pub(super) fn flush(&mut self, out: &mut Vec<AnthropicMessageRef<'a>>) {
        if self.is_empty() {
            return;
        }
        if self.tool_blocks.is_empty()
            && self.user_messages.len() == 1
            && let Some(msg) = self.user_messages.pop()
        {
            out.push(AnthropicMessageRef {
                role: "user",
                content: map_user_content_ref(msg),
            });
            return;
        }
        let mut blocks = std::mem::take(&mut self.tool_blocks);
        for msg in self.user_messages.drain(..) {
            append_user_blocks_ref(&mut blocks, msg);
        }
        let content = if blocks.is_empty() {
            AnthropicWireContentRef::Text("")
        } else {
            AnthropicWireContentRef::Blocks(blocks)
        };
        out.push(AnthropicMessageRef {
            role: "user",
            content,
        });
    }
}

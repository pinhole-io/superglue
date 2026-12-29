use super::part::{map_content_part, map_content_part_ref};
use super::types::{
    AnthropicBlockRef, AnthropicSystemBlockRef, AnthropicSystemRef, AnthropicToolRef,
    AnthropicWireContentRef,
};
use super::*;

pub(in super::super) fn has_cached_blocks(options: &crate::chat::ChatOptions) -> bool {
    options
        .system_prompt_blocks
        .as_ref()
        .is_some_and(|blocks| blocks.iter().any(|b| b.cache && !b.text.is_empty()))
}

pub(super) fn caching_on(options: &crate::chat::ChatOptions) -> bool {
    has_cached_blocks(options)
        || (options.system_prompt_blocks.is_none() && options.system_prompt.is_some())
}

/// How many leading cached system blocks lose their marker to fit `budget`.
pub(super) fn dropped_system_markers(blocks: &[SystemPromptBlock], budget: usize) -> usize {
    blocks
        .iter()
        .filter(|b| b.cache && !b.text.is_empty())
        .count()
        .saturating_sub(budget)
}

/// Anthropic rejects a marker on an empty text block or on a thinking block.
pub(super) fn accepts_marker(block: &Value) -> bool {
    match block["type"].as_str() {
        Some("text") => block["text"].as_str().is_some_and(|t| !t.is_empty()),
        Some("thinking" | "redacted_thinking") | None => false,
        Some(_) => true,
    }
}

pub(super) fn mark_blocks(blocks: &mut [Value]) -> bool {
    let Some(block) = blocks.iter_mut().rev().find(|b| accepts_marker(b)) else {
        return false;
    };
    block["cache_control"] = json!({"type": CACHE_CONTROL_EPHEMERAL});
    true
}

/// Keep the cached system blocks when `instructions` starts with them.
pub(super) fn responses_system(
    options: &crate::chat::ChatOptions,
    instructions: &str,
    built: Value,
) -> Value {
    if has_cached_blocks(options)
        && let Value::Array(mut blocks) = built
        && let Some(stable) = crate::chat::effective_system_prompt(options)
        && let Some(rest) = instructions.strip_prefix(stable.as_str())
    {
        let count = options
            .system_prompt_blocks
            .iter()
            .flatten()
            .filter(|b| !b.text.is_empty())
            .count();
        if rest.is_empty() {
            blocks.truncate(count);
            return Value::Array(blocks);
        }
        if let Some(tail) = rest.strip_prefix("\n\n").filter(|t| !t.is_empty()) {
            blocks.truncate(count);
            blocks.push(json!({"type": "text", "text": tail}));
            return Value::Array(blocks);
        }
    }
    json!(instructions)
}

pub(super) fn should_cache_tools(ctx: &ProviderRequestContext<'_>) -> bool {
    ctx.tools.is_some_and(|specs| !specs.is_empty())
        && (ctx
            .options
            .system_prompt_blocks
            .as_ref()
            .is_some_and(|blocks| blocks.iter().any(|b| b.cache))
            || ctx.options.system_prompt.is_some())
}

pub(super) fn build_system_payload(
    ctx: &ProviderRequestContext<'_>,
    legacy_system: Option<&str>,
    budget: usize,
) -> Option<Value> {
    if let Some(blocks) = &ctx.options.system_prompt_blocks {
        let mut payload = system_blocks_to_json(blocks, budget);
        if let Some(text) = crate::chat::fallback_turn_context_row(ctx.options, ctx.messages) {
            payload.push(json!({"type": "text", "text": text}));
        }
        if payload.is_empty() {
            None
        } else {
            Some(Value::Array(payload))
        }
    } else if let Some(sys) = legacy_system.filter(|s| !s.is_empty()) {
        Some(Value::String(sys.to_string()))
    } else {
        ctx.options
            .system_prompt
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(|sp| Value::String(sp.to_string()))
    }
}

pub(super) fn system_blocks_to_json(blocks: &[SystemPromptBlock], budget: usize) -> Vec<Value> {
    let mut dropped = dropped_system_markers(blocks, budget);
    blocks
        .iter()
        .filter(|b| !b.text.is_empty())
        .map(|block| {
            let mut value = json!({
                "type": "text",
                "text": block.text,
            });
            if block.cache && dropped > 0 {
                dropped -= 1;
            } else if block.cache {
                value["cache_control"] = json!({"type": CACHE_CONTROL_EPHEMERAL});
            }
            value
        })
        .collect()
}

pub(super) fn build_tools(specs: &[ToolSpec], cache_last: bool) -> Vec<Value> {
    let mut sorted: Vec<&ToolSpec> = specs.iter().collect();
    sorted.sort_by(|a, b| a.name.cmp(&b.name));
    let last = sorted.len().saturating_sub(1);
    sorted
        .into_iter()
        .enumerate()
        .map(|(idx, s)| {
            let schema = s.parameters_schema.clone();
            let mut tool = json!({
                "name": s.name,
                "description": s.description,
                "input_schema": schema,
            });
            if cache_last && idx == last {
                tool["cache_control"] = json!({"type": CACHE_CONTROL_EPHEMERAL});
            }
            tool
        })
        .collect()
}

pub(super) fn merge_assistant_tool_calls_into_blocks(
    blocks: &mut Vec<Value>,
    tool_calls: Option<&Vec<ToolCall>>,
) {
    let Some(tcs) = tool_calls else {
        return;
    };
    for tc in tcs {
        if tc.kind != "function" {
            continue;
        }
        let already_present = blocks.iter().any(|b| {
            b.get("type").and_then(|t| t.as_str()) == Some("tool_use")
                && b.get("id").and_then(|id| id.as_str()) == Some(tc.id.as_str())
        });
        if already_present {
            continue;
        }
        let input: Value =
            serde_json::from_str(&tc.function.arguments).unwrap_or_else(|_| json!({}));
        blocks.push(json!({
            "type": "tool_use",
            "id": tc.id,
            "name": tc.function.name,
            "input": input,
        }));
    }
}

pub(super) fn merge_assistant_text_into_blocks(
    blocks: &mut Vec<Value>,
    content: Option<&MessageContent>,
) {
    let Some(text) = content.and_then(|c| c.as_text()) else {
        return;
    };
    if text.is_empty() {
        return;
    }
    let has_text = blocks
        .iter()
        .any(|b| b.get("type").and_then(|t| t.as_str()) == Some("text"));
    if !has_text {
        blocks.push(json!({"type": "text", "text": text}));
    }
}

pub(super) fn append_user_blocks(blocks: &mut Vec<Value>, msg: &ChatMessage) {
    match &msg.content {
        None => {}
        Some(MessageContent::Text(t)) => {
            if !t.is_empty() {
                blocks.push(json!({"type": "text", "text": t}));
            }
        }
        Some(MessageContent::Parts(parts)) => {
            blocks.extend(parts.iter().map(map_content_part));
        }
    }
}

pub(super) fn map_user_content(msg: &ChatMessage) -> Value {
    match &msg.content {
        None => json!(""),
        Some(MessageContent::Text(t)) => json!(t),
        Some(MessageContent::Parts(parts)) => {
            let blocks: Vec<Value> = parts.iter().map(map_content_part).collect();
            json!(blocks)
        }
    }
}

pub(super) fn build_system_ref<'a>(
    ctx: &'a ProviderRequestContext<'a>,
    legacy_system: Option<Cow<'a, str>>,
    budget: usize,
) -> Option<AnthropicSystemRef<'a>> {
    if let Some(blocks) = &ctx.options.system_prompt_blocks {
        let mut dropped = dropped_system_markers(blocks, budget);
        let mut payload: Vec<AnthropicSystemBlockRef<'a>> = blocks
            .iter()
            .filter(|b| !b.text.is_empty())
            .map(|block| {
                let cache = block.cache && dropped == 0;
                if block.cache && dropped > 0 {
                    dropped -= 1;
                }
                AnthropicSystemBlockRef {
                    kind: "text",
                    text: &block.text,
                    cache_control: cache.then_some(EPHEMERAL_CACHE_CONTROL),
                }
            })
            .collect();
        if let Some(text) = crate::chat::fallback_turn_context_row(ctx.options, ctx.messages) {
            payload.push(AnthropicSystemBlockRef {
                kind: "text",
                text,
                cache_control: None,
            });
        }
        if payload.is_empty() {
            None
        } else {
            Some(AnthropicSystemRef::Blocks(payload))
        }
    } else if let Some(sys) = legacy_system.filter(|s| !s.is_empty()) {
        Some(AnthropicSystemRef::Text(sys))
    } else {
        ctx.options
            .system_prompt
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(|sp| AnthropicSystemRef::Text(Cow::Borrowed(sp)))
    }
}

pub(super) fn build_tools_ref<'a>(
    specs: &'a [ToolSpec],
    cache_last: bool,
) -> Vec<AnthropicToolRef<'a>> {
    let mut sorted: Vec<&'a ToolSpec> = specs.iter().collect();
    sorted.sort_by(|a, b| a.name.cmp(&b.name));
    let last = sorted.len().saturating_sub(1);
    sorted
        .into_iter()
        .enumerate()
        .map(|(idx, s)| AnthropicToolRef {
            name: &s.name,
            description: &s.description,
            input_schema: &s.parameters_schema,
            cache_control: (cache_last && idx == last).then_some(EPHEMERAL_CACHE_CONTROL),
        })
        .collect()
}

pub(super) fn append_user_blocks_ref<'a>(
    blocks: &mut Vec<AnthropicBlockRef<'a>>,
    msg: &'a ChatMessage,
) {
    match &msg.content {
        None => {}
        Some(MessageContent::Text(t)) => {
            if !t.is_empty() {
                blocks.push(AnthropicBlockRef::Text {
                    text: Cow::Borrowed(t),
                });
            }
        }
        Some(MessageContent::Parts(parts)) => {
            blocks.extend(parts.iter().map(map_content_part_ref));
        }
    }
}

pub(super) fn map_user_content_ref<'a>(msg: &'a ChatMessage) -> AnthropicWireContentRef<'a> {
    match &msg.content {
        None => AnthropicWireContentRef::Text(""),
        Some(MessageContent::Text(t)) => AnthropicWireContentRef::Text(t),
        Some(MessageContent::Parts(parts)) => {
            AnthropicWireContentRef::Blocks(parts.iter().map(map_content_part_ref).collect())
        }
    }
}

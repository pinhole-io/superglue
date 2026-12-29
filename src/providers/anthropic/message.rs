use super::block_system::{
    mark_blocks, merge_assistant_text_into_blocks, merge_assistant_tool_calls_into_blocks,
};
use super::types::{
    AnthropicBlockRef, AnthropicMessageRef, AnthropicWireContentRef, MarkedBlocksRef,
    PendingUserTurn, PendingUserTurnRef, RawObjectOrEmpty,
};
use super::*;

pub(super) fn mark_last_message(messages: &mut [Value]) -> bool {
    let Some(last) = messages.last_mut() else {
        return false;
    };
    let content = &mut last["content"];
    if let Some(text) = content.as_str().filter(|t| !t.is_empty()) {
        *content = json!([{ "type": "text", "text": text }]);
    }
    content
        .as_array_mut()
        .is_some_and(|blocks| mark_blocks(blocks))
}

pub(super) fn map_messages(messages: &[ChatMessage]) -> (Option<String>, Vec<Value>) {
    let mut system_parts = Vec::new();
    let mut out = Vec::new();
    let mut pending_user = PendingUserTurn::default();

    for msg in messages {
        match msg.role.as_str() {
            "system" => {
                if let Some(c) = &msg.content
                    && let Some(t) = c.as_text()
                {
                    system_parts.push(t.to_string());
                }
            }
            "user" => {
                pending_user.user_messages.push(msg);
            }
            "assistant" => {
                if let Some(blocks) = &msg.provider_blocks {
                    let mut content = crate::openai::anthropic_content_blocks(blocks);
                    if !content.is_empty() {
                        merge_assistant_tool_calls_into_blocks(
                            &mut content,
                            msg.tool_calls.as_ref(),
                        );
                        merge_assistant_text_into_blocks(&mut content, msg.content.as_ref());
                        pending_user.flush(&mut out);
                        out.push(json!({"role": "assistant", "content": content}));
                        continue;
                    }
                }
                let mut blocks = Vec::new();
                if let Some(c) = &msg.content
                    && let Some(t) = c.as_text()
                {
                    blocks.push(json!({"type": "text", "text": t}));
                }
                if let Some(tcs) = &msg.tool_calls {
                    for tc in tcs {
                        if tc.kind == "function" {
                            let input: Value =
                                serde_json::from_str(&tc.function.arguments).unwrap_or(json!({}));
                            blocks.push(json!({
                                "type": "tool_use",
                                "id": tc.id,
                                "name": tc.function.name,
                                "input": input,
                            }));
                        }
                    }
                }
                if !blocks.is_empty() {
                    pending_user.flush(&mut out);
                    out.push(json!({"role": "assistant", "content": blocks}));
                }
            }
            "tool" => {
                let content = msg.content.as_ref().and_then(|c| c.as_text()).unwrap_or("");
                pending_user.tool_blocks.push(json!({
                    "type": "tool_result",
                    "tool_use_id": msg.tool_call_id,
                    "content": content,
                }));
            }
            _ => {}
        }
    }

    pending_user.flush(&mut out);

    let system = if system_parts.is_empty() {
        None
    } else {
        Some(system_parts.join("\n\n"))
    };
    (system, out)
}

pub(super) fn mark_last_message_ref(messages: &mut [AnthropicMessageRef<'_>]) -> bool {
    let Some(last) = messages.last_mut() else {
        return false;
    };
    let blocks = match std::mem::replace(&mut last.content, AnthropicWireContentRef::Text("")) {
        AnthropicWireContentRef::Text("") => return false,
        AnthropicWireContentRef::Text(text) => vec![AnthropicBlockRef::Text {
            text: Cow::Borrowed(text),
        }],
        AnthropicWireContentRef::Blocks(blocks) => blocks,
        AnthropicWireContentRef::Values(mut values) => {
            let marked = mark_blocks(&mut values);
            last.content = AnthropicWireContentRef::Values(values);
            return marked;
        }
        marked @ AnthropicWireContentRef::Marked(_) => {
            last.content = marked;
            return true;
        }
    };
    let index = blocks
        .iter()
        .rposition(|b| !matches!(b, AnthropicBlockRef::Text { text } if text.is_empty()));
    last.content = match index {
        Some(index) => AnthropicWireContentRef::Marked(MarkedBlocksRef { blocks, index }),
        None => AnthropicWireContentRef::Blocks(blocks),
    };
    index.is_some()
}

pub(super) fn map_messages_ref<'a>(
    messages: &'a [ChatMessage],
) -> (Option<Cow<'a, str>>, Vec<AnthropicMessageRef<'a>>) {
    let mut system_parts: Vec<&'a str> = Vec::new();
    let mut out = Vec::with_capacity(messages.len());
    let mut pending_user = PendingUserTurnRef::default();

    for msg in messages {
        match msg.role.as_str() {
            "system" => {
                if let Some(c) = &msg.content
                    && let Some(t) = c.as_text()
                {
                    system_parts.push(t);
                }
            }
            "user" => {
                pending_user.user_messages.push(msg);
            }
            "assistant" => {
                if let Some(blocks) = &msg.provider_blocks {
                    let mut content = crate::openai::anthropic_content_blocks(blocks);
                    if !content.is_empty() {
                        merge_assistant_tool_calls_into_blocks(
                            &mut content,
                            msg.tool_calls.as_ref(),
                        );
                        merge_assistant_text_into_blocks(&mut content, msg.content.as_ref());
                        pending_user.flush(&mut out);
                        out.push(AnthropicMessageRef {
                            role: "assistant",
                            content: AnthropicWireContentRef::Values(content),
                        });
                        continue;
                    }
                }
                let mut blocks = Vec::new();
                if let Some(c) = &msg.content
                    && let Some(t) = c.as_text()
                {
                    blocks.push(AnthropicBlockRef::Text {
                        text: Cow::Borrowed(t),
                    });
                }
                if let Some(tcs) = &msg.tool_calls {
                    for tc in tcs {
                        if tc.kind == "function" {
                            let raw = serde_json::from_str::<&serde_json::value::RawValue>(
                                &tc.function.arguments,
                            )
                            .ok();
                            blocks.push(AnthropicBlockRef::ToolUse {
                                id: &tc.id,
                                name: &tc.function.name,
                                input: RawObjectOrEmpty(raw),
                            });
                        }
                    }
                }
                if !blocks.is_empty() {
                    pending_user.flush(&mut out);
                    out.push(AnthropicMessageRef {
                        role: "assistant",
                        content: AnthropicWireContentRef::Blocks(blocks),
                    });
                }
            }
            "tool" => {
                let content = msg.content.as_ref().and_then(|c| c.as_text()).unwrap_or("");
                pending_user
                    .tool_blocks
                    .push(AnthropicBlockRef::ToolResult {
                        tool_use_id: msg.tool_call_id.as_deref(),
                        content,
                    });
            }
            _ => {}
        }
    }

    pending_user.flush(&mut out);

    let system = match system_parts.len() {
        0 => None,
        1 => Some(Cow::Borrowed(system_parts[0])),
        _ => Some(Cow::Owned(system_parts.join("\n\n"))),
    };
    (system, out)
}

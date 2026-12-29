//! Tool-round message condensing (GlueLLM `condense_tool_messages` parity).

use std::fmt::Write as _;

use crate::openai::{ChatMessage, MessageContent};

use super::aaak::{AaakCompressor, CONDENSE_ANTI_LOOP_SUFFIX};

/// Cap argument previews in condensed summaries so large patch bodies cannot bloat context.
pub(crate) const CONDENSE_ARGS_MAX_CHARS: usize = 240;

pub(crate) fn truncate_args_preview(args: &str) -> String {
    let trimmed = args.trim();
    if trimmed.len() <= CONDENSE_ARGS_MAX_CHARS {
        return trimmed.to_string();
    }
    if let Some((cut, _)) = trimmed.char_indices().nth(CONDENSE_ARGS_MAX_CHARS) {
        let mut out = String::with_capacity(cut + '…'.len_utf8());
        out.push_str(&trimmed[..cut]);
        out.push('…');
        out
    } else {
        trimmed.to_string()
    }
}

fn push_truncated_args_preview(out: &mut String, args: &str) {
    let trimmed = args.trim();
    if trimmed.len() <= CONDENSE_ARGS_MAX_CHARS {
        out.push_str(trimmed);
        return;
    }
    if let Some((cut, _)) = trimmed.char_indices().nth(CONDENSE_ARGS_MAX_CHARS) {
        out.push_str(&trimmed[..cut]);
        out.push('…');
    } else {
        out.push_str(trimmed);
    }
}

/// Return the starting index of a condensable trailing `(assistant, tool+)` round, if any.
pub(crate) fn condensable_round_start(messages: &[ChatMessage]) -> Option<usize> {
    let mut first_tool_idx = messages.len();
    while first_tool_idx > 0 && messages[first_tool_idx - 1].role == "tool" {
        first_tool_idx -= 1;
    }
    if first_tool_idx == messages.len() || first_tool_idx == 0 {
        return None;
    }
    let assistant_idx = first_tool_idx - 1;
    let assistant_msg = &messages[assistant_idx];
    if assistant_msg.role != "assistant" {
        return None;
    }
    if assistant_msg
        .tool_calls
        .as_deref()
        .is_none_or(<[_]>::is_empty)
    {
        return None;
    }
    if assistant_msg
        .content
        .as_ref()
        .and_then(|c| c.as_text())
        .is_some_and(|t| !t.is_empty())
    {
        return None;
    }
    Some(assistant_idx)
}

/// Replace the last pure tool-call round with a single condensed user message.
///
/// Only condenses when the assistant message has tool calls and no visible text content.
///
/// Warning: `aaak_tool_condensing` may rewrite `messages[0]` (the system row) and
/// destroy the prompt-cache prefix on every provider. Keep that flag off unless
/// you accept a cache miss.
pub fn condense_tool_round(messages: &mut Vec<ChatMessage>, aaak_tool_condensing: bool) {
    let Some(assistant_idx) = condensable_round_start(messages) else {
        return;
    };

    let mut condensed_content = {
        let (head, tail) = messages.split_at_mut(assistant_idx);
        if aaak_tool_condensing
            && let Some(sys) = head.first_mut()
            && sys.role == "system"
        {
            AaakCompressor::ensure_preamble_in_system(sys);
        }
        let assistant_msg = &tail[0];
        let tool_calls = assistant_msg.tool_calls.as_deref().unwrap_or(&[]);
        let tool_messages = &tail[1..];

        // Keep name + arguments so the model still knows *what* it already called
        // after we drain the assistant message (which owns `tool_calls`).
        let mut id_to_call: std::collections::HashMap<&str, (&str, &str)> =
            std::collections::HashMap::with_capacity(tool_calls.len());
        for tc in tool_calls {
            id_to_call.insert(
                tc.id.as_str(),
                (tc.function.name.as_str(), tc.function.arguments.as_str()),
            );
        }

        if aaak_tool_condensing {
            AaakCompressor::encode_tool_round_refs(tool_calls, tool_messages, &id_to_call)
        } else {
            let mut summary = String::with_capacity(
                32 + tool_messages.len() * 96 + CONDENSE_ANTI_LOOP_SUFFIX.len(),
            );
            summary.push_str("[Tool Results]");
            for tool_msg in tool_messages {
                let tc_id = tool_msg.tool_call_id.as_deref().unwrap_or("");
                let (name, args) = id_to_call.get(tc_id).copied().unwrap_or((tc_id, ""));
                let result = tool_msg
                    .content
                    .as_ref()
                    .and_then(|c| c.as_text())
                    .unwrap_or("");
                summary.push_str("\n- ");
                summary.push_str(name);
                summary.push('(');
                push_truncated_args_preview(&mut summary, args);
                summary.push_str(") -> ");
                summary.push_str(result);
            }
            summary
        }
    };

    let _ = condensed_content.write_str(CONDENSE_ANTI_LOOP_SUFFIX);

    messages.drain(assistant_idx..);
    messages.push(ChatMessage {
        role: "user".to_string(),
        content: Some(MessageContent::Text(condensed_content)),
        tool_calls: None,
        tool_call_id: None,
        name: None,
        refusal: None,
        provider_blocks: None,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::Fixture as _;
    use crate::openai::{FunctionCall, ToolCall};

    fn assistant_with_tools() -> ChatMessage {
        ChatMessage {
            role: "assistant".into(),
            content: None,
            tool_calls: Some(vec![ToolCall {
                id: "c1".into(),
                kind: "function".into(),
                function: FunctionCall {
                    name: "echo".into(),
                    arguments: r#"{"x":1}"#.into(),
                },
            }]),
            tool_call_id: None,
            name: None,
            refusal: None,
            provider_blocks: None,
        }
    }

    #[test]
    fn condense_replaces_tool_round_with_user_summary() {
        let mut messages = vec![
            assistant_with_tools(),
            ChatMessage {
                role: "tool".into(),
                content: Some(MessageContent::Text(r#"{"ok":true}"#.into())),
                tool_calls: None,
                tool_call_id: Some("c1".into()),
                name: Some("echo".into()),
                refusal: None,
                provider_blocks: None,
            },
        ];
        condense_tool_round(&mut messages, false);
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].role, "user");
        assert!(
            messages[0]
                .content
                .as_ref()
                .and_then(|c| c.as_text())
                .or_fail()
                .contains("[Tool Results]")
        );
        let text = messages[0]
            .content
            .as_ref()
            .and_then(|c| c.as_text())
            .or_fail();
        assert!(text.contains("echo({\"x\":1})"));
        assert!(text.contains("do not re-invoke these same tool calls"));
        assert!(text.contains("you may call new tools"));
        assert!(!text.contains("do not call tools"));
    }

    #[test]
    fn condense_preserves_tool_call_arguments() {
        let mut messages = vec![
            ChatMessage {
                role: "assistant".into(),
                content: None,
                tool_calls: Some(vec![ToolCall {
                    id: "g1".into(),
                    kind: "function".into(),
                    function: FunctionCall {
                        name: "grep".into(),
                        arguments: r#"{"pattern":"condense_tool_round","path":"src/context"}"#
                            .into(),
                    },
                }]),
                tool_call_id: None,
                name: None,
                refusal: None,
                provider_blocks: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: Some(MessageContent::Text(r#"{"match_count":0}"#.into())),
                tool_calls: None,
                tool_call_id: Some("g1".into()),
                name: Some("grep".into()),
                refusal: None,
                provider_blocks: None,
            },
        ];
        condense_tool_round(&mut messages, false);
        let text = messages[0]
            .content
            .as_ref()
            .and_then(|c| c.as_text())
            .or_fail();
        assert!(text.contains("grep("));
        assert!(text.contains("condense_tool_round"));
        assert!(text.contains("src/context"));
        assert!(text.contains(r#"{"match_count":0}"#));
    }

    #[test]
    fn condense_truncates_long_arguments() {
        let long_args = format!(
            r#"{{"patch":"{}"}}"#,
            "x".repeat(CONDENSE_ARGS_MAX_CHARS + 80)
        );
        let mut messages = vec![
            ChatMessage {
                role: "assistant".into(),
                content: None,
                tool_calls: Some(vec![ToolCall {
                    id: "p1".into(),
                    kind: "function".into(),
                    function: FunctionCall {
                        name: "patch".into(),
                        arguments: long_args,
                    },
                }]),
                tool_call_id: None,
                name: None,
                refusal: None,
                provider_blocks: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: Some(MessageContent::Text(r#"{"ok":true}"#.into())),
                tool_calls: None,
                tool_call_id: Some("p1".into()),
                name: Some("patch".into()),
                refusal: None,
                provider_blocks: None,
            },
        ];
        condense_tool_round(&mut messages, false);
        let text = messages[0]
            .content
            .as_ref()
            .and_then(|c| c.as_text())
            .or_fail();
        assert!(text.contains("patch("));
        assert!(text.contains('…'));
        let args_span = text
            .split("patch(")
            .nth(1)
            .and_then(|rest| rest.split(") ->").next())
            .unwrap_or("");
        assert!(args_span.chars().count() <= CONDENSE_ARGS_MAX_CHARS + 1);
    }

    #[test]
    fn condense_after_ask_user_allows_follow_up_tools() {
        let mut messages = vec![
            ChatMessage {
                role: "assistant".into(),
                content: None,
                tool_calls: Some(vec![ToolCall {
                    id: "c1".into(),
                    kind: "function".into(),
                    function: FunctionCall {
                        name: "ask_user".into(),
                        arguments: r#"{"title":"Commit?"}"#.into(),
                    },
                }]),
                tool_call_id: None,
                name: None,
                refusal: None,
                provider_blocks: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: Some(MessageContent::Text(
                    r#"{"answers":{"commit":"Use this message and commit"}}"#.into(),
                )),
                tool_calls: None,
                tool_call_id: Some("c1".into()),
                name: Some("ask_user".into()),
                refusal: None,
                provider_blocks: None,
            },
        ];
        condense_tool_round(&mut messages, false);
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].role, "user");
        let text = messages[0]
            .content
            .as_ref()
            .and_then(|c| c.as_text())
            .or_fail();
        assert!(text.contains("ask_user"));
        assert!(text.contains("Use this message and commit"));
        assert!(text.contains("you may call new tools"));
        assert!(!text.contains("do not call tools"));
    }
}

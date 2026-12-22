//! Async context optimization helpers (LLM calls live here to avoid module cycles).

use tracing::warn;

use crate::context::SummarizeContextConfig;
use crate::context::{
    AaakCompressor, COMPRESS_SYSTEM, COMPRESS_USER_PREFIX, condense_tool_round as condense_round,
    truncate_args_preview,
};
use crate::context::{
    message_text, passthrough_aaak_context, passthrough_at_messages, transcript_from_messages,
};
use crate::http::HttpClient;
use crate::openai::{ChatMessage, ContentPart, MessageContent};
use crate::providers::{ProviderCredentials, parse_model_ref};
use crate::systemone::{Noul, Questions, SystemOneRequest, clip_state, noul_yes, system_one};
use crate::tools::ToolSpec;

use super::{
    ChatError, ChatOptions, ContextBlockProvider, ContextEventLogger, ProviderChatCall,
    provider_chat_post_normalized,
};

/// Use a fast LLM to select relevant tools; falls back to all dynamic tools on error.
pub async fn resolve_tool_route(
    http: &HttpClient,
    credentials: &ProviderCredentials,
    user_context: &str,
    dynamic_specs: &[ToolSpec],
    route_model: &str,
    options: &ChatOptions,
    request_id: &str,
) -> Vec<ToolSpec> {
    if dynamic_specs.is_empty() {
        return Vec::new();
    }

    if parse_model_ref(route_model).provider.uses_system_one() && dynamic_specs.len() <= 20 {
        match resolve_tool_route_system_one(
            http,
            credentials,
            user_context,
            dynamic_specs,
            route_model,
        )
        .await
        {
            Some(specs) => return specs,
            None => {
                warn!(
                    count = dynamic_specs.len(),
                    "typesafe tool routing failed; falling back to all dynamic tools"
                );
                return dynamic_specs.to_vec();
            }
        }
    }

    let mut tool_descriptions = String::new();
    for spec in dynamic_specs {
        let desc = spec
            .description
            .as_deref()
            .unwrap_or(spec.name.as_str())
            .lines()
            .next()
            .unwrap_or(spec.name.as_str());
        tool_descriptions.push_str(&format!("- {}: {desc}\n", spec.name));
    }

    let system = "You are a tool router. Given a user request, select which tools are needed. \
        Respond with a JSON array of tool names: [\"name1\", \"name2\", ...] \
        Use only the exact tool names from the list. If no tools are needed, use [].";
    let user_msg = format!(
        "User request:\n{user_context}\n\nAvailable tools:\n{tool_descriptions}\nWhich tools are needed? Respond with a JSON array only."
    );

    let messages = vec![
        ChatMessage::text("system", system),
        ChatMessage::text("user", user_msg),
    ];

    let mut route_options = options.clone();
    route_options.model = route_model.to_string();
    route_options.max_completion_tokens = Some(256);

    let normalized = match provider_chat_post_normalized(ProviderChatCall {
        http,
        credentials,
        messages: &messages,
        tool_specs: None,
        chat_tools: None,
        chat_tools_raw: None,
        options: &route_options,
        request_id,
        round: 0,
    })
    .await
    {
        Ok((n, _)) => n,
        Err(e) => {
            warn!(
                error = %e,
                count = dynamic_specs.len(),
                "tool routing failed; falling back to all dynamic tools"
            );
            return dynamic_specs.to_vec();
        }
    };

    let text = normalized.content.unwrap_or_default();
    let parsed: serde_json::Value = match serde_json::from_str(text.trim()) {
        Ok(v) => v,
        Err(e) => {
            warn!(
                error = %e,
                preview = %text.chars().take(200).collect::<String>(),
                "tool routing returned invalid JSON; falling back to all dynamic tools"
            );
            return dynamic_specs.to_vec();
        }
    };

    let Some(names) = parsed.as_array() else {
        warn!("tool routing returned non-list; falling back to all dynamic tools");
        return dynamic_specs.to_vec();
    };

    let name_to_spec: std::collections::HashMap<&str, &ToolSpec> =
        dynamic_specs.iter().map(|s| (s.name.as_str(), s)).collect();

    let mut result = Vec::new();
    for name_val in names {
        let Some(name) = name_val.as_str() else {
            continue;
        };
        if let Some(spec) = name_to_spec.get(name) {
            result.push((*spec).clone());
        } else {
            warn!(name, "tool routing returned unrecognized tool name");
        }
    }

    result
}

const TOOL_ROUTE_SYSTEM_ONE_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(400);
const TOOL_ROUTE_NOUL: f64 = 0.5;

async fn resolve_tool_route_system_one(
    http: &HttpClient,
    credentials: &ProviderCredentials,
    user_context: &str,
    dynamic_specs: &[ToolSpec],
    route_model: &str,
) -> Option<Vec<ToolSpec>> {
    let mut questions = Questions::new();
    for spec in dynamic_specs {
        let desc = spec
            .description
            .as_deref()
            .unwrap_or(spec.name.as_str())
            .lines()
            .next()
            .unwrap_or(spec.name.as_str());
        questions.insert(
            spec.name.clone(),
            Noul::new(format!(
                "Does this user request need the tool `{}`?",
                spec.name
            ))
            .criteria(format!("Yes, {desc}"), "No. This tool is not needed."),
        );
    }
    let request =
        SystemOneRequest::new(clip_state(user_context, 0), questions).with_model(route_model);
    let work = system_one(http, credentials, request);
    let response = tokio::time::timeout(TOOL_ROUTE_SYSTEM_ONE_TIMEOUT, work)
        .await
        .ok()?
        .ok()?;
    let mut selected = Vec::new();
    for spec in dynamic_specs {
        let Some(answer) = response.answer(&spec.name) else {
            continue;
        };
        if noul_yes(answer, TOOL_ROUTE_NOUL) {
            selected.push(spec.clone());
        }
    }
    Some(selected)
}

#[must_use]
pub fn user_context_for_route(messages: &[ChatMessage], router_query: &str) -> String {
    messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .and_then(|m| m.content.as_ref())
        .and_then(|c| c.as_text())
        .filter(|t| !t.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| router_query.to_string())
}

const SUMMARIZE_SYSTEM: &str = "You are a conversation summarizer. Produce a concise, factual summary of the \
conversation history provided. Preserve all key facts, decisions, and context \
that would be needed to continue the conversation coherently. Do not add \
opinions or filler — just the essential content, in plain prose.";

const SUMMARIZE_USER_PREFIX: &str = "Summarize the following conversation history concisely so it can be used as \
context for continuing the conversation:\n\n";

/// Options for auxiliary LLM calls (summarize / compress) that must not inherit
/// sampling parameters the parent model rejects (e.g. reasoning models + temperature).
fn auxiliary_chat_options(base: &ChatOptions, model: &str) -> ChatOptions {
    let mut opts = base.clone();
    opts.model = model.to_string();
    opts.temperature = None;
    opts.top_p = None;
    opts.presence_penalty = None;
    opts.frequency_penalty = None;
    opts.reasoning_effort = None;
    opts
}

#[inline]
fn count_utf8_chars(s: &str) -> usize {
    s.bytes().filter(|&b| (b & 0xc0) != 0x80).count()
}

fn estimate_single_message_chars(message: &ChatMessage) -> usize {
    let content_chars = message
        .content
        .as_ref()
        .map_or(0, estimate_message_content_chars);
    let tool_call_chars = message.tool_calls.as_ref().map_or(0, |calls| {
        calls
            .iter()
            .map(|call| {
                count_utf8_chars(&call.function.name)
                    + count_utf8_chars(&call.function.arguments)
                    + count_utf8_chars(&call.id)
            })
            .sum()
    });
    count_utf8_chars(&message.role) + content_chars + tool_call_chars + 16
}

/// Approximate the serialized context size without depending on a tokenizer.
pub(crate) fn estimate_context_chars(messages: &[ChatMessage]) -> usize {
    messages.iter().map(estimate_single_message_chars).sum()
}

fn context_chars_exceeds(messages: &[ChatMessage], max_chars: usize) -> bool {
    let mut total = 0usize;
    for message in messages {
        total = total.saturating_add(estimate_single_message_chars(message));
        if total > max_chars {
            return true;
        }
    }
    false
}

fn estimate_message_content_chars(content: &MessageContent) -> usize {
    match content {
        MessageContent::Text(text) => count_utf8_chars(text),
        MessageContent::Parts(parts) => parts.iter().map(estimate_content_part_chars).sum(),
    }
}

fn estimate_content_part_chars(part: &ContentPart) -> usize {
    match part {
        ContentPart::Text { text } => count_utf8_chars(text),
        ContentPart::ImageUrl { image_url } => count_utf8_chars(&image_url.url),
        ContentPart::ImageRef { hash, filename } => {
            count_utf8_chars(hash) + filename.as_deref().map_or(0, count_utf8_chars)
        }
        ContentPart::File { file } => {
            file.file_data.as_deref().map_or(0, count_utf8_chars)
                + file.file_id.as_deref().map_or(0, count_utf8_chars)
                + file.filename.as_deref().map_or(0, count_utf8_chars)
        }
        ContentPart::InputAudio { input_audio } => count_utf8_chars(&input_audio.data),
    }
}

fn context_fill_percent(prompt_tokens: u32, window_tokens: u32) -> u8 {
    if window_tokens == 0 {
        return 0;
    }
    let pct = (f64::from(prompt_tokens) * 100.0 / f64::from(window_tokens)).round();
    pct.clamp(0.0, 100.0) as u8
}

fn over_size_budget(
    messages: &[ChatMessage],
    config: &SummarizeContextConfig,
    last_prompt_tokens: Option<u32>,
) -> bool {
    match (
        config.context_window_tokens,
        config.fill_percent,
        last_prompt_tokens,
    ) {
        (Some(window), fill, Some(tokens)) if fill > 0 && window > 0 => {
            context_fill_percent(tokens, window) >= fill
        }
        _ => config.max_chars == 0 || context_chars_exceeds(messages, config.max_chars),
    }
}

fn should_summarize(
    messages: &[ChatMessage],
    config: &SummarizeContextConfig,
    last_prompt_tokens: Option<u32>,
) -> bool {
    if !config.enabled || messages.len() <= config.threshold {
        return false;
    }
    if !over_size_budget(messages, config, last_prompt_tokens) {
        return false;
    }
    let has_system = messages
        .first()
        .is_some_and(|message| message.role == "system");
    let start = usize::from(has_system);
    messages.len().saturating_sub(start) > config.keep_recent
}

/// Walk the keep-recent cut back so the retained tail never starts on a `tool`
/// result whose matching `function_call` would be summarized away.
fn align_split_end(messages: &[ChatMessage], start: usize, mut end: usize) -> usize {
    while end > start
        && messages
            .get(end)
            .is_some_and(|message| message.role == "tool")
    {
        end -= 1;
    }
    end
}

fn transcript_line(message: &ChatMessage) -> String {
    let role = message.role.to_uppercase();
    let text = message
        .content
        .as_ref()
        .and_then(|content| content.as_text())
        .unwrap_or("");
    let tool_calls = message.tool_calls.as_deref().unwrap_or(&[]);
    if !tool_calls.is_empty() {
        let calls = tool_calls
            .iter()
            .map(|call| {
                format!(
                    "{}({})",
                    call.function.name,
                    truncate_args_preview(&call.function.arguments)
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        if text.is_empty() {
            return format!("{role}: {calls}");
        }
        return format!("{role}: {text} {calls}");
    }
    if message.role == "tool" {
        let name = message.name.as_deref().unwrap_or("tool");
        if text.is_empty() {
            return format!("{role} {name}:");
        }
        return format!("{role} {name}: {text}");
    }
    format!("{role}: {text}")
}

/// Inputs for [`maybe_summarize_messages`] besides the mutable message list.
pub(crate) struct SummarizeMessagesCall<'a> {
    pub http: &'a HttpClient,
    pub credentials: &'a ProviderCredentials,
    pub config: &'a SummarizeContextConfig,
    pub aaak_enabled: bool,
    pub aaak_model: Option<&'a str>,
    pub summarize_model: &'a str,
    pub options: &'a ChatOptions,
    pub request_id: &'a str,
    pub last_prompt_tokens: Option<u32>,
}

/// Compress old messages when over the configured context-size budget.
pub async fn maybe_summarize_messages(
    messages: &mut Vec<ChatMessage>,
    call: SummarizeMessagesCall<'_>,
) -> Result<bool, ChatError> {
    let SummarizeMessagesCall {
        http,
        credentials,
        config,
        aaak_enabled,
        aaak_model,
        summarize_model,
        options,
        request_id,
        last_prompt_tokens,
    } = call;
    if !should_summarize(messages, config, last_prompt_tokens) {
        return Ok(false);
    }
    let chars_before = estimate_context_chars(messages);

    let system_msg = messages.first().cloned();
    let has_system = system_msg.as_ref().is_some_and(|m| m.role == "system");
    let start = if has_system { 1 } else { 0 };
    if messages.len().saturating_sub(start) <= config.keep_recent {
        return Ok(false);
    }

    let end = align_split_end(
        messages,
        start,
        messages.len().saturating_sub(config.keep_recent),
    );
    if end <= start {
        return Ok(false);
    }
    let old_messages: Vec<ChatMessage> = messages[start..end].to_vec();
    let tail: Vec<ChatMessage> = messages[end..].to_vec();

    let summary_content = if aaak_enabled {
        let compress_model = aaak_model.unwrap_or(summarize_model);
        match compress_messages_aaak(
            http,
            credentials,
            &old_messages,
            compress_model,
            options,
            request_id,
        )
        .await
        {
            Ok(encoded) if !encoded.trim().is_empty() => {
                format!("[AAAK CTX]\n{encoded}\n[/AAAK CTX]")
            }
            Ok(_) => return Ok(false),
            Err(e) => {
                warn!(error = %e, "AAAK context compression failed; continuing with original messages");
                return Ok(false);
            }
        }
    } else {
        let transcript = old_messages
            .iter()
            .map(transcript_line)
            .collect::<Vec<_>>()
            .join("\n");

        let api_messages = vec![
            ChatMessage::text("system", SUMMARIZE_SYSTEM),
            ChatMessage::text("user", format!("{SUMMARIZE_USER_PREFIX}{transcript}")),
        ];

        let sum_options = auxiliary_chat_options(options, summarize_model);

        let (normalized, _) = provider_chat_post_normalized(ProviderChatCall {
            http,
            credentials,
            messages: &api_messages,
            tool_specs: None,
            chat_tools: None,
            chat_tools_raw: None,
            options: &sum_options,
            request_id,
            round: 0,
        })
        .await?;
        let text = normalized.content.unwrap_or_default();
        if text.trim().is_empty() {
            return Ok(false);
        }
        format!("[Conversation Summary]\n{text}")
    };

    let mut new_messages = Vec::new();
    if has_system {
        let mut sys = system_msg.unwrap();
        if aaak_enabled {
            AaakCompressor::ensure_preamble_in_system(&mut sys);
        }
        new_messages.push(sys);
    }
    new_messages.push(ChatMessage {
        role: "user".to_string(),
        content: Some(MessageContent::Text(summary_content)),
        tool_calls: None,
        tool_call_id: None,
        name: None,
        refusal: None,
        provider_blocks: None,
    });
    new_messages.extend(tail);
    let chars_after = estimate_context_chars(&new_messages);
    if let Some(logger) = &options.context_event_logger {
        logger.log(format!(
            "context summarize before_messages={} after_messages={} before_chars={} after_chars={} threshold={} max_chars={} keep_recent={}",
            messages.len(),
            new_messages.len(),
            chars_before,
            chars_after,
            config.threshold,
            config.max_chars,
            config.keep_recent,
        ));
    }
    *messages = new_messages;
    Ok(true)
}

async fn compress_messages_aaak(
    http: &HttpClient,
    credentials: &ProviderCredentials,
    old_messages: &[ChatMessage],
    compress_model: &str,
    options: &ChatOptions,
    request_id: &str,
) -> Result<String, ChatError> {
    if old_messages
        .iter()
        .any(|m| message_text(m).contains("[AAAK CTX]"))
    {
        return Ok(passthrough_aaak_context(old_messages));
    }

    if old_messages
        .iter()
        .any(|m| message_text(m).trim().starts_with("[AT]"))
    {
        return Ok(passthrough_at_messages(old_messages));
    }

    let transcript = transcript_from_messages(old_messages);
    let messages = vec![
        ChatMessage::text("system", COMPRESS_SYSTEM),
        ChatMessage::text("user", format!("{COMPRESS_USER_PREFIX}{transcript}")),
    ];

    let mut compress_options = auxiliary_chat_options(options, compress_model);
    compress_options.max_completion_tokens = Some(512);

    let (normalized, _) = provider_chat_post_normalized(ProviderChatCall {
        http,
        credentials,
        messages: &messages,
        tool_specs: None,
        chat_tools: None,
        chat_tools_raw: None,
        options: &compress_options,
        request_id,
        round: 0,
    })
    .await?;

    Ok(normalized.content.unwrap_or_default().trim().to_string())
}

/// Minimum characters a condense must save. A 3-character win still resets the
/// Responses `previous_response_id` chain and destroys the prompt cache.
const CONDENSE_MIN_SAVINGS_CHARS: usize = 256;

fn condense_saves_enough(chars_before: usize, chars_after: usize) -> bool {
    chars_before.saturating_sub(chars_after) >= CONDENSE_MIN_SAVINGS_CHARS
}

pub fn condense_tool_round(
    messages: &mut Vec<ChatMessage>,
    aaak_tool_condensing: bool,
    context_block_provider: Option<&ContextBlockProvider>,
    context_event_logger: Option<&ContextEventLogger>,
) {
    let Some(assistant_idx) = crate::context::condensable_round_start(messages) else {
        if let Some(provider) = context_block_provider {
            let context_block = provider.render();
            if !context_block.trim().is_empty()
                && let Some(message) = messages.last_mut()
                && message.role == "user"
                && let Some(MessageContent::Text(content)) = message.content.as_mut()
            {
                content.push_str("\n\n");
                content.push_str(&context_block);
            }
        }
        return;
    };

    let len_before = messages.len();
    let round_chars_before = estimate_context_chars(&messages[assistant_idx..]);
    let saved_sys0_content =
        if aaak_tool_condensing && messages.first().is_some_and(|m| m.role == "system") {
            messages[0].content.clone()
        } else {
            None
        };
    let has_sys0 = aaak_tool_condensing && messages.first().is_some_and(|m| m.role == "system");
    let sys_chars_before = if has_sys0 {
        estimate_context_chars(&messages[..1])
    } else {
        0
    };
    let saved_round = messages[assistant_idx..].to_vec();

    condense_round(messages, aaak_tool_condensing);

    let round_chars_after = if messages.len() > assistant_idx {
        estimate_context_chars(&messages[assistant_idx..])
    } else {
        0
    };
    let sys_chars_after = if has_sys0 {
        estimate_context_chars(&messages[..1])
    } else {
        0
    };
    let delta_before = round_chars_before + sys_chars_before;
    let delta_after = round_chars_after + sys_chars_after;

    if messages.len() != len_before && !condense_saves_enough(delta_before, delta_after) {
        messages.truncate(assistant_idx);
        messages.extend(saved_round);
        if has_sys0 && let Some(sys) = messages.first_mut() {
            sys.content = saved_sys0_content;
        }
        if let Some(logger) = context_event_logger {
            let chars_before = estimate_context_chars(messages);
            let chars_after = chars_before - delta_before + delta_after;
            logger.log(format!(
                "context condense skipped before_messages={} before_chars={} after_chars={} aaak={}",
                len_before, chars_before, chars_after, aaak_tool_condensing
            ));
        }
        if let Some(provider) = context_block_provider {
            let context_block = provider.render();
            if !context_block.trim().is_empty() {
                messages.push(ChatMessage::text("user", context_block));
            }
        }
        return;
    }
    if messages.len() != len_before
        && let Some(logger) = context_event_logger
    {
        let chars_after = estimate_context_chars(messages);
        let chars_before = chars_after - delta_after + delta_before;
        logger.log(format!(
            "context condense before_messages={} after_messages={} before_chars={} after_chars={} aaak={}",
            len_before,
            messages.len(),
            chars_before,
            chars_after,
            aaak_tool_condensing,
        ));
    }
    let Some(provider) = context_block_provider else {
        return;
    };
    let context_block = provider.render();
    if context_block.trim().is_empty() {
        return;
    }
    if let Some(message) = messages.last_mut()
        && message.role == "user"
        && let Some(MessageContent::Text(content)) = message.content.as_mut()
    {
        content.push_str("\n\n");
        content.push_str(&context_block);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai::{FunctionCall, ToolCall};

    fn tool_round() -> Vec<ChatMessage> {
        vec![
            ChatMessage {
                role: "assistant".into(),
                content: None,
                tool_calls: Some(vec![ToolCall {
                    id: "call_1".into(),
                    kind: "function".into(),
                    function: FunctionCall {
                        name: "grep".into(),
                        arguments: r#"{"pattern":"needle"}"#.into(),
                    },
                }]),
                tool_call_id: None,
                name: None,
                refusal: None,
                provider_blocks: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: Some(MessageContent::Text(r#"{"count":1}"#.into())),
                tool_calls: None,
                tool_call_id: Some("call_1".into()),
                name: Some("grep".into()),
                refusal: None,
                provider_blocks: None,
            },
        ]
    }

    #[test]
    fn preserves_unprofitable_tool_round_and_appends_context_block() {
        let provider = ContextBlockProvider::new(|| "[Notepad index]\nentry-1".into());
        let mut messages = tool_round();

        condense_tool_round(&mut messages, false, Some(&provider), None);

        let text = messages
            .last()
            .unwrap()
            .content
            .as_ref()
            .unwrap()
            .as_text()
            .unwrap();
        assert!(text.contains("[Notepad index]\nentry-1"));
        assert!(messages.iter().any(|message| {
            message
                .tool_calls
                .as_ref()
                .is_some_and(|calls| calls[0].function.name == "grep")
        }));
    }

    #[test]
    fn does_not_append_empty_context_block() {
        let provider = ContextBlockProvider::new(String::new);
        let mut messages = tool_round();

        condense_tool_round(&mut messages, false, Some(&provider), None);

        let text = messages
            .last()
            .unwrap()
            .content
            .as_ref()
            .unwrap()
            .as_text()
            .unwrap();
        assert!(!text.contains("Notepad index"));
    }

    #[test]
    fn tiny_condense_savings_are_rejected() {
        let chars_before = 208_085;
        let chars_after = 208_082;
        assert!(!condense_saves_enough(chars_before, chars_after));
        assert!(condense_saves_enough(chars_before, chars_before - 256));
    }

    #[test]
    fn message_count_alone_does_not_trigger_summarization() {
        let config = SummarizeContextConfig {
            enabled: true,
            threshold: 3,
            keep_recent: 2,
            max_chars: 10_000,
            ..SummarizeContextConfig::default()
        };
        let messages = (0..20)
            .map(|index| ChatMessage::text("user", format!("small tool round {index}")))
            .collect::<Vec<_>>();

        assert!(!should_summarize(&messages, &config, None));
    }

    #[test]
    fn oversized_history_triggers_summarization() {
        let config = SummarizeContextConfig {
            enabled: true,
            threshold: 3,
            keep_recent: 2,
            max_chars: 100,
            ..SummarizeContextConfig::default()
        };
        let messages = (0..5)
            .map(|index| {
                ChatMessage::text("user", format!("large result {index} {}", "x".repeat(50)))
            })
            .collect::<Vec<_>>();

        assert!(should_summarize(&messages, &config, None));
    }

    #[test]
    fn measured_fill_below_window_percent_does_not_summarize() {
        let config = SummarizeContextConfig {
            enabled: true,
            threshold: 3,
            keep_recent: 2,
            max_chars: 100,
            context_window_tokens: Some(400_000),
            fill_percent: 70,
        };
        let messages = (0..8)
            .map(|index| {
                ChatMessage::text("user", format!("large result {index} {}", "x".repeat(50)))
            })
            .collect::<Vec<_>>();

        assert!(!should_summarize(&messages, &config, Some(84_000)));
        assert!(should_summarize(&messages, &config, Some(280_000)));
    }

    #[test]
    fn summarize_split_never_starts_tail_on_orphan_tool() {
        let mut messages = vec![ChatMessage::text("user", "start")];
        messages.extend(tool_round());
        messages.push(ChatMessage::text("user", "next"));
        messages.push(ChatMessage::text("assistant", "ok"));
        let start = 0;
        let end = align_split_end(&messages, start, messages.len().saturating_sub(2));
        assert!(end > start);
        assert_ne!(messages[end].role, "tool");
    }

    #[test]
    fn transcript_line_keeps_tool_calls_and_paths() {
        let assistant = &tool_round()[0];
        let tool = &tool_round()[1];
        let assistant_line = transcript_line(assistant);
        let tool_line = transcript_line(tool);
        assert!(assistant_line.contains("grep"));
        assert!(assistant_line.contains("needle"));
        assert!(tool_line.contains("grep"));
        assert!(tool_line.contains(r#"{"count":1}"#));
    }

    #[test]
    fn exact_tool_content_survives_long_condensed_turn_under_budget() {
        let exact_old_string = "pub fn target() {\n    return_exact_bytes();\n}";
        let config = SummarizeContextConfig {
            enabled: true,
            threshold: 3,
            keep_recent: 12,
            max_chars: 100_000,
            ..SummarizeContextConfig::default()
        };
        let mut messages = (0..40)
            .map(|index| ChatMessage::text("user", format!("[Tool Results]\nround {index}")))
            .collect::<Vec<_>>();
        messages[8] = ChatMessage::text("user", format!("[Tool Results]\n{exact_old_string}"));

        assert!(!should_summarize(&messages, &config, None));
        assert!(
            messages
                .iter()
                .any(|message| message.content.as_ref().is_some_and(|content| {
                    content
                        .as_text()
                        .is_some_and(|text| text.contains(exact_old_string))
                }))
        );
    }

    #[tokio::test]
    async fn typesafe_route_selects_noul_yes_tools() {
        use crate::http::{ClientConfig, RetryPolicy};
        use crate::providers::ProviderId;
        use crate::tools::ToolSpec;
        use serde_json::json;
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "model": "jev-latest",
                "answers": {
                    "read": { "type": "noul", "noul": 0.9 },
                    "write": { "type": "noul", "noul": 0.1 }
                },
                "usage": { "input_tokens": 4, "output_tokens": 1 }
            })))
            .mount(&server)
            .await;

        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::TypeSafe, "ts-test");
        creds.insert_base_url(ProviderId::TypeSafe, server.uri());
        let http = HttpClient::new(ClientConfig {
            retry: RetryPolicy {
                max_retries: 0,
                ..RetryPolicy::default()
            },
            ..ClientConfig::default()
        })
        .expect("http");
        let specs = vec![
            ToolSpec::new("read", json!({})).with_description("Read a file"),
            ToolSpec::new("write", json!({})).with_description("Write a file"),
        ];
        let selected = resolve_tool_route(
            &http,
            &creds,
            "please read the file",
            &specs,
            "typesafe:jev-latest",
            &ChatOptions::default(),
            "req",
        )
        .await;
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].name, "read");
    }

    #[test]
    fn estimate_context_chars_counts_multipart_text_images_and_files() {
        use crate::openai::{ContentPart, FileContent, ImageUrl};

        let multipart = ChatMessage {
            role: "user".into(),
            content: Some(MessageContent::Parts(vec![
                ContentPart::Text {
                    text: "hello world".into(),
                },
                ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: "data:image/png;base64,AAAA".into(),
                        detail: None,
                    },
                },
                ContentPart::ImageRef {
                    hash: "deadbeef".into(),
                    filename: Some("shot.png".into()),
                },
                ContentPart::File {
                    file: FileContent {
                        file_data: Some("BBBB".into()),
                        file_id: Some("file_123".into()),
                        filename: Some("doc.pdf".into()),
                    },
                },
            ])),
            tool_calls: None,
            tool_call_id: None,
            name: None,
            refusal: None,
            provider_blocks: None,
        };

        let expected_parts_chars = "hello world".chars().count()
            + "data:image/png;base64,AAAA".chars().count()
            + "deadbeef".chars().count()
            + "shot.png".chars().count()
            + "BBBB".chars().count()
            + "file_123".chars().count()
            + "doc.pdf".chars().count();
        let expected_total = "user".chars().count() + 16 + expected_parts_chars;

        assert_eq!(estimate_context_chars(&[multipart]), expected_total);
    }
}

use super::*;

pub(super) fn transcript_line(message: &ChatMessage) -> String {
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

    let system_msg = messages.first().filter(|m| m.role == "system").cloned();
    let start = usize::from(system_msg.is_some());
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
    if let Some(mut sys) = system_msg {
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

pub(super) async fn compress_messages_aaak(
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
pub(super) const CONDENSE_MIN_SAVINGS_CHARS: usize = 256;

pub(super) fn condense_saves_enough(chars_before: usize, chars_after: usize) -> bool {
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

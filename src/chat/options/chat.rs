use super::*;

impl TurnContext {
    /// Render [`ChatOptions::volatile_suffix_blocks`] and fix the anchor in `messages`.
    pub(crate) fn new(options: &ChatOptions, messages: &[ChatMessage]) -> Self {
        let body = options
            .volatile_suffix_blocks
            .iter()
            .flatten()
            .map(|block| block.text.as_str())
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join("\n\n");
        if body.is_empty() {
            return Self::default();
        }
        let body = body.replace("</turn_context", "&lt;/turn_context");
        let block = format!("{TURN_CONTEXT_OPEN}\n{body}\n{TURN_CONTEXT_CLOSE}");
        let anchor = messages
            .iter()
            .rposition(|message| message.role == "user")
            .map_or_else(
                || TurnContextAnchor::AfterPrefix(injected_system_prefix_count(options)),
                TurnContextAnchor::User,
            );
        Self {
            pinned: Some((block, anchor)),
        }
    }

    /// The rendered block when the request had no user row to carry it.
    pub(crate) fn fallback_block(&self) -> Option<&str> {
        match &self.pinned {
            Some((block, TurnContextAnchor::AfterPrefix(_))) => Some(block),
            _ => None,
        }
    }

    /// Follow the anchor through a summarization that replaced the head of the history.
    pub(crate) fn rebase_after_summary(&mut self, len_before: usize, messages: &[ChatMessage]) {
        let Some((_, TurnContextAnchor::User(index))) = &mut self.pinned else {
            return;
        };
        let summary = usize::from(messages.first().is_some_and(|m| m.role == "system"));
        let removed = len_before.saturating_sub(messages.len());
        let shifted = index.saturating_sub(removed);
        *index = if shifted > summary && messages.get(shifted).is_some_and(|m| m.role == "user") {
            shifted
        } else {
            summary
        };
    }

    /// Copy of `messages` with the block at the pinned anchor.
    pub(crate) fn apply<'a>(&self, messages: &'a [ChatMessage]) -> Cow<'a, [ChatMessage]> {
        let Some((block, anchor)) = &self.pinned else {
            return Cow::Borrowed(messages);
        };
        let mut owned = Vec::with_capacity(messages.len() + 1);
        owned.extend_from_slice(messages);
        match *anchor {
            TurnContextAnchor::User(index) => {
                if let Some(message) = owned.get_mut(index) {
                    message.content = Some(match message.content.take() {
                        Some(MessageContent::Text(text)) => {
                            MessageContent::Text(lead_with(block, &text))
                        }
                        Some(MessageContent::Parts(mut parts)) => {
                            if let Some(ContentPart::Text { text }) = parts.first_mut() {
                                *text = lead_with(block, text);
                            } else {
                                parts.insert(
                                    0,
                                    ContentPart::Text {
                                        text: block.clone(),
                                    },
                                );
                            }
                            MessageContent::Parts(parts)
                        }
                        None => MessageContent::Text(block.clone()),
                    });
                }
            }
            TurnContextAnchor::AfterPrefix(prefix) => {
                let at = owned
                    .iter()
                    .take(prefix)
                    .take_while(|message| message.role == "system")
                    .count();
                owned.insert(at, ChatMessage::text("system", block));
            }
        }
        Cow::Owned(owned)
    }
}

pub(super) fn lead_with(block: &str, text: &str) -> String {
    if text.is_empty() {
        block.to_string()
    } else {
        format!("{block}\n\n{text}")
    }
}

/// Find a fallback turn-context row that [`TurnContext::apply`] inserted.
pub(crate) fn fallback_turn_context_row<'a>(
    options: &ChatOptions,
    messages: &'a [ChatMessage],
) -> Option<&'a str> {
    if options
        .volatile_suffix_blocks
        .as_ref()
        .is_none_or(Vec::is_empty)
    {
        return None;
    }
    messages
        .iter()
        .skip(injected_system_prefix_count(options).min(messages.len()))
        .take_while(|message| message.role == "system")
        .filter_map(|message| message.content.as_ref()?.as_text())
        .find(|text| text.starts_with(TURN_CONTEXT_OPEN) && text.ends_with(TURN_CONTEXT_CLOSE))
}

#[must_use]
pub fn prompt_prefix_hash(options: &ChatOptions, tool_names: &[&str]) -> u64 {
    let mut hasher = DefaultHasher::new();
    if let Some(blocks) = &options.system_prompt_blocks {
        for block in blocks {
            block.text.hash(&mut hasher);
        }
    } else if let Some(sp) = &options.system_prompt {
        sp.hash(&mut hasher);
    }
    for name in tool_names {
        name.hash(&mut hasher);
    }
    hasher.finish()
}

pub(crate) fn log_prefix_guard(
    options: &ChatOptions,
    tool_specs: Option<&[crate::tools::ToolSpec]>,
    last_hash: &mut Option<u64>,
) {
    let Some(logger) = &options.context_event_logger else {
        return;
    };
    let names: Vec<&str> = tool_specs
        .unwrap_or(&[])
        .iter()
        .map(|s| s.name.as_str())
        .collect();
    let hash = prompt_prefix_hash(options, &names);
    if let Some(prev) = *last_hash
        && prev != hash
    {
        logger.log(format!(
            "context prefix_hash_changed prev={prev:016x} now={hash:016x} tools={}",
            names.len()
        ));
    }
    *last_hash = Some(hash);
}

pub(crate) fn notify_llm_payload(
    options: &ChatOptions,
    round: u32,
    request_id: &str,
    messages: &[ChatMessage],
) {
    if let Some(observer) = &options.llm_payload_observer {
        observer.notify(LlmPayloadSnapshot {
            round,
            request_id: request_id.to_string(),
            model: options.model.clone(),
            system_prompt: effective_system_prompt(options),
            messages: messages.to_vec(),
        });
    }
}

impl Default for ChatOptions {
    fn default() -> Self {
        ChatOptions {
            base_url: String::new(),
            api_key: secrecy::SecretString::from(String::new()),
            model: String::new(),
            max_tool_rounds: 0,
            system_prompt: None,
            system_prompt_blocks: None,
            volatile_suffix_blocks: None,
            prompt_cache_key: None,
            temperature: None,
            top_p: None,
            n: None,
            max_completion_tokens: None,
            tool_result_max_chars: 0,
            presence_penalty: None,
            frequency_penalty: None,
            stop: None,
            response_format: None,
            tool_choice: None,
            parallel_tool_calls: None,
            logprobs: None,
            top_logprobs: None,
            seed: None,
            store: None,
            service_tier: None,
            reasoning_effort: None,
            reasoning_summary: reasoning::ReasoningSummaryLevel::default(),
            extra_json: None,
            status_emitter: None,
            llm_payload_observer: None,
            request_id: None,
            cancel: None,
            model_fallback: None,
            provider_credentials: None,
            tool_mode: ToolMode::default(),
            tool_route_model: None,
            code_limits: CodeLimits::default(),
            condense_tool_messages: false,
            aaak_tool_condensing: false,
            summarize_context: SummarizeContextConfig::default(),
            aaak_compression_enabled: false,
            aaak_compression_model: None,
            context_block_provider: None,
            context_event_logger: None,
            image_store: None,
            transition_log: None,
            answer_after_tool_cap: false,
        }
    }
}

impl ChatOptions {
    pub fn new(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        ChatOptions {
            base_url: base_url.into(),
            api_key: secrecy::SecretString::from(api_key.into()),
            model: model.into(),
            max_tool_rounds: 16,
            ..Default::default()
        }
    }
}

impl From<proto::ChatOptions> for ChatOptions {
    fn from(p: proto::ChatOptions) -> Self {
        ChatOptions {
            base_url: if p.base_url.is_empty() {
                "https://api.openai.com".to_string()
            } else {
                p.base_url
            },
            api_key: secrecy::SecretString::from(p.api_key),
            model: if p.model.is_empty() {
                "gpt-5.4-nano-2026-03-17-mini".to_string()
            } else {
                p.model
            },
            max_tool_rounds: if p.max_tool_rounds == 0 {
                16
            } else {
                p.max_tool_rounds
            },
            system_prompt: p.system_prompt,
            system_prompt_blocks: None,
            volatile_suffix_blocks: None,
            prompt_cache_key: None,
            temperature: p.temperature,
            top_p: p.top_p,
            n: None,
            max_completion_tokens: p.max_completion_tokens,
            tool_result_max_chars: 0,
            presence_penalty: p.presence_penalty,
            frequency_penalty: p.frequency_penalty,
            stop: p.stop.map(StopSequence::One),
            response_format: None,
            tool_choice: None,
            parallel_tool_calls: p.parallel_tool_calls,
            logprobs: p.logprobs,
            top_logprobs: p.top_logprobs,
            seed: p.seed,
            store: p.store,
            service_tier: p.service_tier,
            reasoning_effort: p.reasoning_effort,
            reasoning_summary: p
                .reasoning_summary
                .as_deref()
                .and_then(reasoning::ReasoningSummaryLevel::parse_str)
                .unwrap_or_default(),
            extra_json: p
                .extra_json
                .as_ref()
                .and_then(|s| serde_json::from_str(s).ok()),
            status_emitter: None,
            llm_payload_observer: None,
            request_id: None,
            cancel: None,
            model_fallback: None,
            provider_credentials: None,
            tool_mode: parse_tool_mode(p.tool_mode.as_deref()),
            tool_route_model: p.tool_route_model,
            code_limits: CodeLimits::default(),
            condense_tool_messages: p.condense_tool_messages.unwrap_or(false),
            aaak_tool_condensing: p.aaak_tool_condensing.unwrap_or(false),
            summarize_context: SummarizeContextConfig {
                enabled: p.summarize_context_enabled.unwrap_or(false),
                threshold: usize::try_from(p.summarize_context_threshold.unwrap_or(20))
                    .unwrap_or(20),
                keep_recent: usize::try_from(p.summarize_context_keep_recent.unwrap_or(6))
                    .unwrap_or(12),
                max_chars: 800_000,
                ..SummarizeContextConfig::default()
            },
            aaak_compression_enabled: p.aaak_compression_enabled.unwrap_or(false),
            aaak_compression_model: p.aaak_compression_model,
            context_block_provider: None,
            context_event_logger: None,
            image_store: None,
            transition_log: None,
            answer_after_tool_cap: false,
        }
    }
}

pub(crate) fn parse_tool_mode(s: Option<&str>) -> ToolMode {
    s.map(ToolMode::parse).unwrap_or_default()
}

/// Strips injected leading and trailing `system` rows.
///
/// Drops at most `injected_prefix` leading `system` rows and `injected_suffix`
/// trailing `system` rows. A caller-supplied `system` row after the injected
/// prefix is kept.
#[must_use]
pub fn conversation_messages_for_client(
    messages: &[ChatMessage],
    injected_prefix: usize,
    injected_suffix: usize,
) -> Vec<ChatMessage> {
    let (start, end) = conversation_slice_bounds(messages, injected_prefix, injected_suffix);
    messages[start..end].to_vec()
}

pub(crate) fn into_conversation_messages_for_client(
    mut messages: Vec<ChatMessage>,
    injected_prefix: usize,
    injected_suffix: usize,
) -> Vec<ChatMessage> {
    let (start, end) = conversation_slice_bounds(&messages, injected_prefix, injected_suffix);
    messages.truncate(end);
    if start > 0 {
        messages.drain(..start);
    }
    messages
}

pub(super) fn conversation_slice_bounds(
    messages: &[ChatMessage],
    injected_prefix: usize,
    injected_suffix: usize,
) -> (usize, usize) {
    let mut start = 0;
    while start < injected_prefix && start < messages.len() && messages[start].role == "system" {
        start += 1;
    }
    let mut end = messages.len();
    let mut stripped = 0;
    while stripped < injected_suffix && end > start && messages[end - 1].role == "system" {
        end -= 1;
        stripped += 1;
    }
    (start, end)
}

pub(crate) fn terminal_assistant_for_history(
    model_msg: &ChatMessage,
    final_content: &Option<String>,
) -> ChatMessage {
    let model_text = model_msg.content.as_ref().and_then(MessageContent::as_text);
    match final_content {
        Some(t) if model_text != Some(t.as_str()) => {
            let mut m = model_msg.clone();
            m.content = Some(MessageContent::Text(t.clone()));
            m
        }
        _ => model_msg.clone(),
    }
}

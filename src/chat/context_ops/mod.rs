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

mod message;

pub(crate) use message::SummarizeMessagesCall;
#[cfg(test)]
use message::{condense_saves_enough, transcript_line};
pub use message::{condense_tool_round, maybe_summarize_messages};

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

#[cfg(test)]
mod tests;

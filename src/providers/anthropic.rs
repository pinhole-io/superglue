//! Anthropic Messages API adapter.

use std::borrow::Cow;

use secrecy::ExposeSecret;
use serde::ser::SerializeMap;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::chat::SystemPromptBlock;
use crate::http::join_base_url;
use crate::openai::{
    ChatMessage, ContentPart, FileContent, FunctionCall, MessageContent, ToolCall,
};
use crate::tools::ToolSpec;

use super::adapter::{
    LlmProvider, NormalizedCompletion, NormalizedResponse, ProviderParseError, ProviderRequest,
    ProviderRequestBytes, ProviderRequestContext, ProviderResponsesContext, encode_request_bytes,
};
use super::credentials::api_key_id;
use super::model_ref::wire_model_id;
use super::provider_id::ProviderId;
use super::rate_limit::RateLimitKey;

const ANTHROPIC_VERSION: &str = "2023-06-01";
const CACHE_CONTROL_EPHEMERAL: &str = "ephemeral";
/// Anthropic accepts at most four `cache_control` breakpoints in one request.
const MAX_CACHE_BREAKPOINTS: usize = 4;

#[derive(Debug, Clone, Copy)]
pub struct AnthropicProvider;

impl AnthropicProvider {
    #[must_use]
    pub fn new() -> Self {
        Self
    }

    fn build_chat_meta(
        &self,
        ctx: &ProviderRequestContext<'_>,
    ) -> (
        String,
        Vec<(String, String)>,
        String,
        super::rate_limit::RateLimitKey,
    ) {
        let base_url = ctx.credentials.base_url_for(ProviderId::Anthropic);
        let url = join_base_url(&base_url, "/v1/messages");
        let api_key = ctx
            .credentials
            .key_for(ProviderId::Anthropic)
            .unwrap_or_else(|err| panic!("credentials checked before build: {err}"));
        let headers = vec![
            ("x-api-key".to_string(), api_key.expose_secret().to_string()),
            (
                "anthropic-version".to_string(),
                ANTHROPIC_VERSION.to_string(),
            ),
            ("Content-Type".to_string(), "application/json".to_string()),
        ];
        let wire_model = wire_model_id(ctx.model_ref, &base_url, ProviderId::Anthropic);
        let rate_limit_key = RateLimitKey {
            provider: ctx.model_ref.provider,
            key_id: api_key_id(&api_key),
        };
        (url, headers, wire_model, rate_limit_key)
    }
}

impl LlmProvider for AnthropicProvider {
    fn provider_id(&self) -> ProviderId {
        ProviderId::Anthropic
    }

    fn build_chat_request(&self, ctx: &ProviderRequestContext<'_>) -> ProviderRequest {
        let (url, headers, wire_model, rate_limit_key) = self.build_chat_meta(ctx);

        let (legacy_system, mut messages) = map_messages(ctx.messages);
        let max_tokens = ctx.options.max_completion_tokens.unwrap_or(4096);
        let cache = CachePlan::new(ctx);
        let cached_message = cache.message && mark_last_message(&mut messages);
        let system_budget = cache.system_budget(cached_message);

        let mut body = json!({
            "model": wire_model,
            "max_tokens": max_tokens,
            "messages": messages,
        });

        if let Some(system) = build_system_payload(ctx, legacy_system.as_deref(), system_budget) {
            body["system"] = system;
        }

        if let Some(specs) = ctx.tools {
            body["tools"] = json!(build_tools(specs, cache.tools));
        }

        if ctx.stream {
            body["stream"] = json!(true);
        }

        if anthropic_supports_sampling_params(&ctx.model_ref.model)
            && let Some(temp) = ctx.options.temperature
        {
            body["temperature"] = json!(temp);
        }

        apply_thinking_and_extra(&mut body, ctx.options, max_tokens);

        ProviderRequest {
            url,
            headers,
            body,
            rate_limit_key,
            model_ref: ctx.model_ref.clone(),
            bare_model: ctx.model_ref.model.clone(),
        }
    }

    fn build_chat_request_bytes(&self, ctx: &ProviderRequestContext<'_>) -> ProviderRequestBytes {
        let extra_map = ctx
            .options
            .extra_json
            .as_ref()
            .and_then(|v| v.as_object())
            .filter(|m| !m.is_empty());
        let overrides_required = extra_map.is_some_and(|m| {
            m.contains_key("model") || m.contains_key("max_tokens") || m.contains_key("messages")
        });
        if overrides_required {
            let req = self.build_chat_request(ctx);
            let body = encode_request_bytes(&req.body);
            return ProviderRequestBytes {
                url: req.url,
                headers: req.headers,
                body,
                rate_limit_key: req.rate_limit_key,
            };
        }

        let (url, headers, wire_model, rate_limit_key) = self.build_chat_meta(ctx);
        let (legacy_system, mut messages) = map_messages_ref(ctx.messages);
        let max_tokens = ctx.options.max_completion_tokens.unwrap_or(4096);
        let cache = CachePlan::new(ctx);
        let cached_message = cache.message && mark_last_message_ref(&mut messages);

        let system = build_system_ref(ctx, legacy_system, cache.system_budget(cached_message));
        let tools = ctx.tools.map(|specs| build_tools_ref(specs, cache.tools));
        let stream = ctx.stream.then_some(true);
        let temperature = anthropic_supports_sampling_params(&ctx.model_ref.model)
            .then_some(ctx.options.temperature)
            .flatten();
        let thinking = ctx
            .options
            .reasoning_effort
            .as_deref()
            .and_then(|effort| {
                crate::chat::reasoning::anthropic_thinking_budget_tokens(effort, max_tokens)
            })
            .map(|budget_tokens| AnthropicThinkingRef {
                kind: "enabled",
                budget_tokens,
            });

        let omit = |key: &str| extra_map.is_none_or(|m| !m.contains_key(key));
        let req_ref = AnthropicChatRequestRef {
            model: &wire_model,
            max_tokens,
            messages,
            system: omit("system").then_some(system).flatten(),
            tools: omit("tools").then_some(tools).flatten(),
            stream: omit("stream").then_some(stream).flatten(),
            temperature: omit("temperature").then_some(temperature).flatten(),
            thinking: omit("thinking").then_some(thinking).flatten(),
            extra_json: extra_map,
        };
        let body = encode_request_bytes(&req_ref);

        ProviderRequestBytes {
            url,
            headers,
            body,
            rate_limit_key,
        }
    }

    fn parse_chat_response(
        &self,
        json: &Value,
    ) -> Result<NormalizedCompletion, ProviderParseError> {
        let resp = AnthropicMessageResponse::deserialize(json)?;
        Ok(normalize_anthropic_response(resp))
    }

    fn parse_chat_response_bytes(
        &self,
        bytes: &[u8],
    ) -> Result<NormalizedCompletion, ProviderParseError> {
        let resp: AnthropicMessageResponse = serde_json::from_slice(bytes)?;
        Ok(normalize_anthropic_response(resp))
    }

    fn build_responses_request(&self, ctx: &ProviderResponsesContext<'_>) -> ProviderRequest {
        let instructions = ctx
            .body
            .get("instructions")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty());
        let chat_ctx = ProviderRequestContext {
            model_ref: ctx.model_ref,
            credentials: ctx.credentials,
            messages: ctx.messages,
            tools: ctx.tools,
            chat_tools: None,
            chat_tools_raw: None,
            stream: ctx.stream,
            options: ctx.options,
        };
        let mut req = self.build_chat_request(&chat_ctx);
        if let Some(sys) = instructions {
            req.body["system"] = responses_system(ctx.options, sys, req.body["system"].take());
        }
        req
    }

    fn parse_responses_response(
        &self,
        json: &Value,
    ) -> Result<NormalizedResponse, ProviderParseError> {
        let normalized = self.parse_chat_response(json)?;
        let id = uuid::Uuid::new_v4().to_string();
        let mut output = Vec::new();
        if let Some(text) = normalized.content.filter(|t| !t.is_empty()) {
            output.push(json!({
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text}],
            }));
        }
        for tc in &normalized.tool_calls {
            if tc.kind == "function" {
                output.push(json!({
                    "type": "function_call",
                    "call_id": tc.id,
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                }));
            }
        }
        Ok(NormalizedResponse {
            id,
            output: Value::Array(output),
            usage: normalized.usage,
            provider_blocks: normalized.provider_blocks.clone(),
        })
    }

    fn supports_previous_response_id(&self) -> bool {
        false
    }

    fn supports_file_upload(&self) -> bool {
        true
    }
}

fn normalize_anthropic_response(resp: AnthropicMessageResponse) -> NormalizedCompletion {
    let mut text_parts = Vec::new();
    let mut tool_calls = Vec::new();
    let mut provider_blocks = Vec::new();
    for block in &resp.content {
        match block {
            AnthropicContentBlock::Text { text } => {
                text_parts.push(text.clone());
                provider_blocks.push(json!({"type": "text", "text": text}));
            }
            AnthropicContentBlock::Thinking {
                thinking,
                signature,
            } => {
                let mut value = json!({"type": "thinking", "thinking": thinking});
                if let Some(sig) = signature {
                    value["signature"] = json!(sig);
                }
                provider_blocks.push(value);
            }
            AnthropicContentBlock::RedactedThinking { data } => {
                provider_blocks.push(json!({"type": "redacted_thinking", "data": data}));
            }
            AnthropicContentBlock::ToolUse { id, name, input } => {
                tool_calls.push(ToolCall {
                    id: id.clone(),
                    kind: "function".to_string(),
                    function: FunctionCall {
                        name: name.clone(),
                        arguments: input.to_string(),
                    },
                });
                provider_blocks.push(json!({
                    "type": "tool_use",
                    "id": id,
                    "name": name,
                    "input": input,
                }));
            }
        }
    }
    let content = if text_parts.is_empty() {
        None
    } else {
        Some(text_parts.join(""))
    };
    let usage = resp.usage.map(usage_from_anthropic);
    let finish_reason = if resp.stop_reason == "tool_use" {
        Some("tool_calls".to_string())
    } else {
        Some("stop".to_string())
    };
    NormalizedCompletion {
        content,
        tool_calls,
        usage,
        finish_reason,
        stop_reason: Some(resp.stop_reason),
        provider_blocks: if provider_blocks.is_empty() {
            None
        } else {
            Some(provider_blocks)
        },
    }
}

#[derive(Debug, Deserialize)]
struct AnthropicMessageResponse {
    content: Vec<AnthropicContentBlock>,
    #[serde(default)]
    stop_reason: String,
    usage: Option<AnthropicUsage>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AnthropicContentBlock {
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
struct AnthropicUsage {
    input_tokens: u32,
    output_tokens: u32,
    #[serde(default)]
    cache_creation_input_tokens: Option<u32>,
    #[serde(default)]
    cache_read_input_tokens: Option<u32>,
}

fn usage_from_anthropic(u: AnthropicUsage) -> crate::proto::Usage {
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
pub(super) fn full_input_tokens(input: u32, read: Option<u32>, written: Option<u32>) -> u32 {
    input
        .saturating_add(read.unwrap_or(0))
        .saturating_add(written.unwrap_or(0))
}

struct CachePlan {
    tools: bool,
    message: bool,
}

impl CachePlan {
    fn new(ctx: &ProviderRequestContext<'_>) -> Self {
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

    fn system_budget(&self, cached_message: bool) -> usize {
        MAX_CACHE_BREAKPOINTS - usize::from(self.tools) - usize::from(cached_message)
    }
}

pub(super) fn has_cached_blocks(options: &crate::chat::ChatOptions) -> bool {
    options
        .system_prompt_blocks
        .as_ref()
        .is_some_and(|blocks| blocks.iter().any(|b| b.cache && !b.text.is_empty()))
}

fn caching_on(options: &crate::chat::ChatOptions) -> bool {
    has_cached_blocks(options)
        || (options.system_prompt_blocks.is_none() && options.system_prompt.is_some())
}

/// How many leading cached system blocks lose their marker to fit `budget`.
fn dropped_system_markers(blocks: &[SystemPromptBlock], budget: usize) -> usize {
    blocks
        .iter()
        .filter(|b| b.cache && !b.text.is_empty())
        .count()
        .saturating_sub(budget)
}

/// Anthropic rejects a marker on an empty text block or on a thinking block.
fn accepts_marker(block: &Value) -> bool {
    match block["type"].as_str() {
        Some("text") => block["text"].as_str().is_some_and(|t| !t.is_empty()),
        Some("thinking" | "redacted_thinking") | None => false,
        Some(_) => true,
    }
}

fn mark_blocks(blocks: &mut [Value]) -> bool {
    let Some(block) = blocks.iter_mut().rev().find(|b| accepts_marker(b)) else {
        return false;
    };
    block["cache_control"] = json!({"type": CACHE_CONTROL_EPHEMERAL});
    true
}

fn mark_last_message(messages: &mut [Value]) -> bool {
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

/// Keep the cached system blocks when `instructions` starts with them.
fn responses_system(options: &crate::chat::ChatOptions, instructions: &str, built: Value) -> Value {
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

fn should_cache_tools(ctx: &ProviderRequestContext<'_>) -> bool {
    ctx.tools.is_some_and(|specs| !specs.is_empty())
        && (ctx
            .options
            .system_prompt_blocks
            .as_ref()
            .is_some_and(|blocks| blocks.iter().any(|b| b.cache))
            || ctx.options.system_prompt.is_some())
}

fn build_system_payload(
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

fn system_blocks_to_json(blocks: &[SystemPromptBlock], budget: usize) -> Vec<Value> {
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

fn build_tools(specs: &[ToolSpec], cache_last: bool) -> Vec<Value> {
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

fn merge_assistant_tool_calls_into_blocks(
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

fn merge_assistant_text_into_blocks(blocks: &mut Vec<Value>, content: Option<&MessageContent>) {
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

#[derive(Default)]
struct PendingUserTurn<'a> {
    tool_blocks: Vec<Value>,
    user_messages: Vec<&'a ChatMessage>,
}

impl<'a> PendingUserTurn<'a> {
    fn is_empty(&self) -> bool {
        self.tool_blocks.is_empty() && self.user_messages.is_empty()
    }

    fn flush(&mut self, out: &mut Vec<Value>) {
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

fn map_messages(messages: &[ChatMessage]) -> (Option<String>, Vec<Value>) {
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

fn append_user_blocks(blocks: &mut Vec<Value>, msg: &ChatMessage) {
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

fn map_user_content(msg: &ChatMessage) -> Value {
    match &msg.content {
        None => json!(""),
        Some(MessageContent::Text(t)) => json!(t),
        Some(MessageContent::Parts(parts)) => {
            let blocks: Vec<Value> = parts.iter().map(map_content_part).collect();
            json!(blocks)
        }
    }
}

fn map_content_part(part: &ContentPart) -> Value {
    match part {
        ContentPart::Text { text } => json!({"type": "text", "text": text}),
        ContentPart::ImageUrl { image_url } => map_image_url(&image_url.url),
        ContentPart::File { file } => map_file_part(file),
        ContentPart::ImageRef { hash, .. } => json!({
            "type": "text",
            "text": format!("[unresolved image_ref: {hash}]")
        }),
        ContentPart::InputAudio { .. } => json!({
            "type": "text",
            "text": "[audio input not supported on anthropic adapter]"
        }),
    }
}

fn map_image_url(url: &str) -> Value {
    if let Some(rest) = url.strip_prefix("data:")
        && let Some((media_type, data)) = rest.split_once(";base64,")
        && !media_type.is_empty()
    {
        return json!({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media_type,
                "data": data,
            }
        });
    }
    json!({
        "type": "image",
        "source": {
            "type": "url",
            "url": url,
        }
    })
}

fn map_file_part(file: &FileContent) -> Value {
    if let Some(data) = &file.file_data {
        let media = infer_media_type(file.filename.as_deref());
        if media == "application/pdf" {
            json!({
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": media,
                    "data": data,
                }
            })
        } else {
            json!({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media,
                    "data": data,
                }
            })
        }
    } else if let Some(id) = &file.file_id {
        json!({
            "type": "text",
            "text": format!("[file_id: {id}]")
        })
    } else {
        json!({"type": "text", "text": "[empty file part]"})
    }
}

fn infer_media_type(filename: Option<&str>) -> &'static str {
    match filename {
        Some(f) if f.ends_with(".pdf") => "application/pdf",
        Some(f) if f.ends_with(".png") => "image/png",
        Some(f) if f.ends_with(".jpg") || f.ends_with(".jpeg") => "image/jpeg",
        Some(f) if f.ends_with(".gif") => "image/gif",
        Some(f) if f.ends_with(".webp") => "image/webp",
        _ => "application/octet-stream",
    }
}

fn apply_thinking_and_extra(body: &mut Value, options: &crate::chat::ChatOptions, max_tokens: u32) {
    if let Some(effort) = options.reasoning_effort.as_deref()
        && let Some(budget) =
            crate::chat::reasoning::anthropic_thinking_budget_tokens(effort, max_tokens)
    {
        body["thinking"] = json!({
            "type": "enabled",
            "budget_tokens": budget,
        });
    }
    if let Some(extra) = &options.extra_json {
        merge_extra_json(body, extra);
    }
}

fn merge_extra_json(body: &mut Value, extra: &Value) {
    if let (Value::Object(body_map), Value::Object(extra_map)) = (body, extra) {
        for (k, v) in extra_map {
            body_map.insert(k.clone(), v.clone());
        }
    }
}

#[derive(Serialize)]
struct AnthropicChatRequestRef<'a> {
    model: &'a str,
    max_tokens: u32,
    messages: Vec<AnthropicMessageRef<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<AnthropicSystemRef<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<AnthropicToolRef<'a>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<AnthropicThinkingRef>,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    extra_json: Option<&'a serde_json::Map<String, Value>>,
}

#[derive(Serialize)]
struct AnthropicThinkingRef {
    #[serde(rename = "type")]
    kind: &'static str,
    budget_tokens: u32,
}

#[derive(Serialize)]
pub(super) struct CacheControlRef {
    #[serde(rename = "type")]
    kind: &'static str,
}

pub(super) const EPHEMERAL_CACHE_CONTROL: CacheControlRef = CacheControlRef {
    kind: CACHE_CONTROL_EPHEMERAL,
};

#[derive(Serialize)]
#[serde(untagged)]
enum AnthropicSystemRef<'a> {
    Text(Cow<'a, str>),
    Blocks(Vec<AnthropicSystemBlockRef<'a>>),
}

#[derive(Serialize)]
struct AnthropicSystemBlockRef<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    text: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_control: Option<CacheControlRef>,
}

#[derive(Serialize)]
struct AnthropicToolRef<'a> {
    name: &'a str,
    description: &'a Option<String>,
    input_schema: &'a Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_control: Option<CacheControlRef>,
}

#[derive(Serialize)]
struct AnthropicMessageRef<'a> {
    role: &'static str,
    content: AnthropicWireContentRef<'a>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum AnthropicWireContentRef<'a> {
    Text(&'a str),
    Blocks(Vec<AnthropicBlockRef<'a>>),
    Values(Vec<Value>),
    Marked(MarkedBlocksRef<'a>),
}

/// Blocks of one message, where block `index` carries a cache breakpoint.
struct MarkedBlocksRef<'a> {
    blocks: Vec<AnthropicBlockRef<'a>>,
    index: usize,
}

#[derive(Serialize)]
struct MarkedBlockRef<'b, 'a> {
    #[serde(flatten)]
    block: &'b AnthropicBlockRef<'a>,
    cache_control: CacheControlRef,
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

fn mark_last_message_ref(messages: &mut [AnthropicMessageRef<'_>]) -> bool {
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

struct RawObjectOrEmpty<'a>(Option<&'a serde_json::value::RawValue>);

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
enum AnthropicBlockRef<'a> {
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
enum AnthropicSourceRef<'a> {
    Base64 { media_type: &'a str, data: &'a str },
    Url { url: &'a str },
}

fn build_system_ref<'a>(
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

fn build_tools_ref<'a>(specs: &'a [ToolSpec], cache_last: bool) -> Vec<AnthropicToolRef<'a>> {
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

#[derive(Default)]
struct PendingUserTurnRef<'a> {
    tool_blocks: Vec<AnthropicBlockRef<'a>>,
    user_messages: Vec<&'a ChatMessage>,
}

impl<'a> PendingUserTurnRef<'a> {
    fn is_empty(&self) -> bool {
        self.tool_blocks.is_empty() && self.user_messages.is_empty()
    }

    fn flush(&mut self, out: &mut Vec<AnthropicMessageRef<'a>>) {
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

fn map_messages_ref<'a>(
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

fn append_user_blocks_ref<'a>(blocks: &mut Vec<AnthropicBlockRef<'a>>, msg: &'a ChatMessage) {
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

fn map_user_content_ref<'a>(msg: &'a ChatMessage) -> AnthropicWireContentRef<'a> {
    match &msg.content {
        None => AnthropicWireContentRef::Text(""),
        Some(MessageContent::Text(t)) => AnthropicWireContentRef::Text(t),
        Some(MessageContent::Parts(parts)) => {
            AnthropicWireContentRef::Blocks(parts.iter().map(map_content_part_ref).collect())
        }
    }
}

fn map_content_part_ref<'a>(part: &'a ContentPart) -> AnthropicBlockRef<'a> {
    match part {
        ContentPart::Text { text } => AnthropicBlockRef::Text {
            text: Cow::Borrowed(text),
        },
        ContentPart::ImageUrl { image_url } => map_image_url_ref(&image_url.url),
        ContentPart::File { file } => map_file_part_ref(file),
        ContentPart::ImageRef { hash, .. } => AnthropicBlockRef::Text {
            text: Cow::Owned(format!("[unresolved image_ref: {hash}]")),
        },
        ContentPart::InputAudio { .. } => AnthropicBlockRef::Text {
            text: Cow::Borrowed("[audio input not supported on anthropic adapter]"),
        },
    }
}

fn map_image_url_ref<'a>(url: &'a str) -> AnthropicBlockRef<'a> {
    if let Some(rest) = url.strip_prefix("data:")
        && let Some((media_type, data)) = rest.split_once(";base64,")
        && !media_type.is_empty()
    {
        return AnthropicBlockRef::Image {
            source: AnthropicSourceRef::Base64 { media_type, data },
        };
    }
    AnthropicBlockRef::Image {
        source: AnthropicSourceRef::Url { url },
    }
}

fn map_file_part_ref<'a>(file: &'a FileContent) -> AnthropicBlockRef<'a> {
    if let Some(data) = &file.file_data {
        let media_type = infer_media_type(file.filename.as_deref());
        let source = AnthropicSourceRef::Base64 { media_type, data };
        if media_type == "application/pdf" {
            AnthropicBlockRef::Document { source }
        } else {
            AnthropicBlockRef::Image { source }
        }
    } else if let Some(id) = &file.file_id {
        AnthropicBlockRef::Text {
            text: Cow::Owned(format!("[file_id: {id}]")),
        }
    } else {
        AnthropicBlockRef::Text {
            text: Cow::Borrowed("[empty file part]"),
        }
    }
}

/// Newer Anthropic models reject `temperature` / `top_p` / `top_k` entirely.
fn anthropic_supports_sampling_params(model: &str) -> bool {
    let model = model.to_ascii_lowercase();
    if model.contains("sonnet-5") {
        return false;
    }
    if model.contains("opus-4-7") || model.contains("opus-4-8") {
        return false;
    }
    if model.contains("fable") {
        return false;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::ChatOptions;
    use crate::fixture::Fixture as _;
    use crate::openai::{ChatMessage, MessageContent};
    use crate::providers::adapter::ProviderResponsesContext;
    use crate::providers::credentials::ProviderCredentials;
    use crate::providers::model_ref::ModelRef;

    #[test]
    fn sonnet_5_rejects_sampling_params() {
        assert!(!anthropic_supports_sampling_params("claude-sonnet-5"));
        assert!(!anthropic_supports_sampling_params(
            "anthropic:claude-sonnet-5@20260203"
        ));
    }

    #[test]
    fn older_sonnet_keeps_sampling_params() {
        assert!(anthropic_supports_sampling_params("claude-sonnet-4-6"));
        assert!(anthropic_supports_sampling_params(
            "claude-3-5-sonnet-20241022"
        ));
    }

    #[test]
    fn system_blocks_emit_cache_control() {
        let blocks = vec![
            SystemPromptBlock::cached("stable base"),
            SystemPromptBlock::uncached("dynamic tail"),
        ];
        let payload = system_blocks_to_json(&blocks, MAX_CACHE_BREAKPOINTS);
        assert_eq!(payload.len(), 2);
        assert_eq!(
            payload[0]["cache_control"]["type"].as_str(),
            Some(CACHE_CONTROL_EPHEMERAL)
        );
        assert!(payload[1].get("cache_control").is_none());
    }

    #[test]
    fn build_request_marks_last_tool_cacheable() {
        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::Anthropic, "sk-ant-test");
        let model_ref = ModelRef {
            provider: ProviderId::Anthropic,
            capability: None,
            model: "claude-sonnet-4-20250514".into(),
            raw: "anthropic:claude-sonnet-4-20250514".into(),
        };
        let options = ChatOptions {
            system_prompt_blocks: Some(vec![SystemPromptBlock::cached("base")]),
            ..Default::default()
        };
        let specs = vec![
            ToolSpec {
                name: "zebra".into(),
                description: None,
                parameters_schema: json!({"type": "object"}),
                static_tool: false,
            },
            ToolSpec {
                name: "alpha".into(),
                description: None,
                parameters_schema: json!({"type": "object"}),
                static_tool: false,
            },
        ];
        let ctx = ProviderRequestContext {
            model_ref: &model_ref,
            credentials: &creds,
            messages: &[ChatMessage::text("user", "hi")],
            tools: Some(&specs),
            chat_tools: None,
            chat_tools_raw: None,
            stream: false,
            options: &options,
        };
        let req = AnthropicProvider::new().build_chat_request(&ctx);
        let tools = req.body["tools"].as_array().or_fail_with("tools array");
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0]["name"].as_str(), Some("alpha"));
        assert!(tools[0].get("cache_control").is_none());
        assert_eq!(
            tools[1]["cache_control"]["type"].as_str(),
            Some(CACHE_CONTROL_EPHEMERAL)
        );
        let system = req.body["system"].as_array().or_fail_with("system blocks");
        assert_eq!(system.len(), 1);
        assert_eq!(
            system[0]["cache_control"]["type"].as_str(),
            Some(CACHE_CONTROL_EPHEMERAL)
        );
    }

    #[test]
    fn build_request_carries_turn_context_in_the_user_message() {
        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::Anthropic, "sk-ant-test");
        let model_ref = ModelRef {
            provider: ProviderId::Anthropic,
            capability: None,
            model: "claude-sonnet-4-20250514".into(),
            raw: "anthropic:claude-sonnet-4-20250514".into(),
        };
        let options = ChatOptions {
            system_prompt_blocks: Some(vec![SystemPromptBlock::cached("base")]),
            volatile_suffix_blocks: Some(vec![SystemPromptBlock::uncached("todos")]),
            ..Default::default()
        };
        let mut messages = Vec::new();
        crate::chat::prepend_system_messages(&options, &mut messages);
        messages.push(ChatMessage::text("user", "hi"));
        let request = crate::chat::TurnContext::new(&options, &messages).apply(&messages);
        let ctx = ProviderRequestContext {
            model_ref: &model_ref,
            credentials: &creds,
            messages: &request,
            tools: None,
            chat_tools: None,
            chat_tools_raw: None,
            stream: false,
            options: &options,
        };
        let provider = AnthropicProvider::new();
        let value = provider.build_chat_request(&ctx).body;
        let bytes: Value =
            serde_json::from_slice(&provider.build_chat_request_bytes(&ctx).body).or_fail();
        for body in [value, bytes] {
            let system = body["system"].as_array().or_fail_with("system blocks");
            assert_eq!(system.len(), 1);
            assert_eq!(system[0]["text"], "base");
            let sent = body["messages"].to_string();
            assert!(
                sent.contains(r"<turn_context>\ntodos\n</turn_context>\n\nhi"),
                "{sent}"
            );
        }

        let without_user = [messages[0].clone(), ChatMessage::text("assistant", "hi")];
        let request = crate::chat::TurnContext::new(&options, &without_user).apply(&without_user);
        let ctx = ProviderRequestContext {
            messages: &request,
            ..ctx
        };
        let value = provider.build_chat_request(&ctx).body;
        let bytes: Value =
            serde_json::from_slice(&provider.build_chat_request_bytes(&ctx).body).or_fail();
        for body in [value, bytes] {
            assert_eq!(
                body["system"][1]["text"],
                "<turn_context>\ntodos\n</turn_context>"
            );
        }
    }

    #[test]
    fn anthropic_usage_maps_cache_reads() {
        let usage = usage_from_anthropic(AnthropicUsage {
            input_tokens: 100,
            output_tokens: 10,
            cache_creation_input_tokens: Some(80),
            cache_read_input_tokens: Some(60),
        });
        assert_eq!(usage.cached_tokens, Some(60));
        assert_eq!(usage.prompt_tokens, 240);
        assert_eq!(usage.total_tokens, 250);
    }

    fn anthropic_fixture() -> (ProviderCredentials, ModelRef) {
        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::Anthropic, "sk-ant-test");
        let model_ref = ModelRef {
            provider: ProviderId::Anthropic,
            capability: None,
            model: "claude-sonnet-4-20250514".into(),
            raw: "anthropic:claude-sonnet-4-20250514".into(),
        };
        (creds, model_ref)
    }

    #[test]
    fn build_request_marks_the_last_message_within_four_breakpoints() {
        let (creds, model_ref) = anthropic_fixture();
        let options = ChatOptions {
            system_prompt_blocks: Some(
                ["a", "b", "c", "d"].map(SystemPromptBlock::cached).to_vec(),
            ),
            ..Default::default()
        };
        let specs = [ToolSpec::new("echo", json!({"type": "object"}))];
        let text = [ChatMessage::text("user", "hi")];
        let mut result = ChatMessage::text("tool", "ok");
        result.tool_call_id = Some("toolu_1".into());
        let tool_tail = [ChatMessage::text("user", "hi"), result];
        let provider = AnthropicProvider::new();
        for messages in [&text[..], &tool_tail[..]] {
            let ctx = ProviderRequestContext {
                model_ref: &model_ref,
                credentials: &creds,
                messages,
                tools: Some(&specs),
                chat_tools: None,
                chat_tools_raw: None,
                stream: false,
                options: &options,
            };
            let value = provider.build_chat_request(&ctx).body;
            let bytes: Value =
                serde_json::from_slice(&provider.build_chat_request_bytes(&ctx).body).or_fail();
            assert_eq!(value, bytes);
            let markers = value.to_string().matches("cache_control").count();
            assert_eq!(markers, 4);
            let content = value["messages"][0]["content"]
                .as_array()
                .or_fail_with("message blocks");
            let last = content.last().or_fail_with("last block");
            assert_eq!(last["cache_control"]["type"], CACHE_CONTROL_EPHEMERAL);
            assert_eq!(
                value["system"][3]["cache_control"]["type"],
                CACHE_CONTROL_EPHEMERAL
            );
        }
    }

    #[test]
    fn build_request_leaves_messages_unmarked_without_caching() {
        let (creds, model_ref) = anthropic_fixture();
        let options = ChatOptions::default();
        let ctx = ProviderRequestContext {
            model_ref: &model_ref,
            credentials: &creds,
            messages: &[ChatMessage::text("user", "hi")],
            tools: None,
            chat_tools: None,
            chat_tools_raw: None,
            stream: false,
            options: &options,
        };
        let body = AnthropicProvider::new().build_chat_request(&ctx).body;
        assert_eq!(body["messages"][0]["content"], "hi");
    }

    #[test]
    fn responses_request_keeps_cached_system_blocks() {
        let (creds, model_ref) = anthropic_fixture();
        let options = ChatOptions {
            system_prompt_blocks: Some(vec![SystemPromptBlock::cached("base")]),
            ..Default::default()
        };
        for (instructions, extra) in [("base", None), ("base\n\nmind", Some("mind"))] {
            let body = json!({ "instructions": instructions });
            let ctx = ProviderResponsesContext {
                model_ref: &model_ref,
                credentials: &creds,
                body: &body,
                messages: &[ChatMessage::text("user", "hi")],
                tools: None,
                stream: false,
                options: &options,
            };
            let req = AnthropicProvider::new().build_responses_request(&ctx);
            let system = req.body["system"].as_array().or_fail_with("system blocks");
            assert_eq!(system[0]["cache_control"]["type"], CACHE_CONTROL_EPHEMERAL);
            assert_eq!(system.get(1).and_then(|b| b["text"].as_str()), extra);
        }
    }

    #[test]
    fn responses_build_hits_messages_path_and_headers() {
        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::Anthropic, "sk-ant-test");
        let model_ref = ModelRef {
            provider: ProviderId::Anthropic,
            capability: None,
            model: "claude-sonnet-4-20250514".into(),
            raw: "anthropic:claude-sonnet-4-20250514".into(),
        };
        let options = ChatOptions::default();
        let body = json!({"model": "anthropic:claude-sonnet-4-20250514", "input": "hi"});
        let ctx = ProviderResponsesContext {
            model_ref: &model_ref,
            credentials: &creds,
            body: &body,
            messages: &[ChatMessage::text("user", "hi")],
            tools: None,
            stream: false,
            options: &options,
        };
        let req = AnthropicProvider::new().build_responses_request(&ctx);
        assert!(req.url.ends_with("/v1/messages"));
        assert!(
            req.headers
                .iter()
                .any(|(k, _)| k.eq_ignore_ascii_case("x-api-key"))
        );
        assert!(
            req.headers
                .iter()
                .any(|(k, v)| k == "anthropic-version" && v == "2023-06-01")
        );
    }

    #[test]
    fn responses_thinking_enabled_from_reasoning_effort() {
        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::Anthropic, "sk-ant-test");
        let model_ref = ModelRef {
            provider: ProviderId::Anthropic,
            capability: None,
            model: "claude-sonnet-4-20250514".into(),
            raw: "anthropic:claude-sonnet-4-20250514".into(),
        };
        let options = ChatOptions {
            reasoning_effort: Some("medium".into()),
            max_completion_tokens: Some(8192),
            ..Default::default()
        };
        let body = json!({"model": "anthropic:claude-sonnet-4-20250514", "input": "hi"});
        let ctx = ProviderResponsesContext {
            model_ref: &model_ref,
            credentials: &creds,
            body: &body,
            messages: &[ChatMessage::text("user", "hi")],
            tools: None,
            stream: false,
            options: &options,
        };
        let req = AnthropicProvider::new().build_responses_request(&ctx);
        assert_eq!(req.body["thinking"]["type"].as_str(), Some("enabled"));
        assert!(req.body["thinking"]["budget_tokens"].as_u64().unwrap_or(0) > 0);
    }

    #[test]
    fn assistant_thinking_blocks_replay_in_order() {
        let message = ChatMessage {
            role: "assistant".into(),
            content: Some(MessageContent::Text("done".into())),
            tool_calls: None,
            tool_call_id: None,
            name: None,
            refusal: None,
            provider_blocks: Some(vec![
                json!({"type": "thinking", "thinking": "one", "signature": "sig-a"}),
                json!({"type": "openai_reasoning", "reasoning_content": "skip-me"}),
                json!({"type": "thinking", "thinking": "two", "signature": "sig-b"}),
                json!({"type": "text", "text": "done"}),
            ]),
        };
        let (_, mapped) = map_messages(&[ChatMessage::text("user", "hi"), message]);
        let blocks = mapped[1]["content"]
            .as_array()
            .or_fail_with("assistant blocks");
        assert_eq!(blocks.len(), 3);
        assert_eq!(blocks[0]["signature"], "sig-a");
        assert_eq!(blocks[1]["signature"], "sig-b");
        assert_eq!(blocks[2]["text"], "done");
    }

    #[test]
    fn openai_reasoning_envelope_does_not_replace_assistant_text() {
        let message = ChatMessage {
            role: "assistant".into(),
            content: Some(MessageContent::Text("visible".into())),
            tool_calls: None,
            tool_call_id: None,
            name: None,
            refusal: None,
            provider_blocks: Some(vec![json!({
                "type": "openai_reasoning",
                "reasoning_content": "hidden"
            })]),
        };
        let (_, mapped) = map_messages(&[message]);
        assert_eq!(mapped[0]["content"][0]["text"], "visible");
    }

    #[test]
    fn parse_responses_maps_tool_use_to_function_call() {
        let provider = AnthropicProvider::new();
        let json = json!({
            "content": [{
                "type": "tool_use",
                "id": "toolu_1",
                "name": "echo",
                "input": {"x": 1}
            }],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 10, "output_tokens": 5}
        });
        let normalized = provider.parse_responses_response(&json).or_fail();
        let output = normalized.output.as_array().or_fail_with("output array");
        assert_eq!(output.len(), 1);
        assert_eq!(output[0]["type"].as_str(), Some("function_call"));
        assert_eq!(output[0]["name"].as_str(), Some("echo"));
        assert_eq!(output[0]["call_id"].as_str(), Some("toolu_1"));
    }

    #[test]
    fn adjacent_tool_and_user_messages_coalesce_with_tool_results_first() {
        use crate::openai::ImageUrl;

        let assistant_tool_use = ChatMessage {
            role: "assistant".into(),
            content: None,
            tool_calls: Some(vec![
                ToolCall {
                    id: "toolu_1".into(),
                    kind: "function".into(),
                    function: FunctionCall {
                        name: "step_one".into(),
                        arguments: r#"{"a":1}"#.into(),
                    },
                },
                ToolCall {
                    id: "toolu_2".into(),
                    kind: "function".into(),
                    function: FunctionCall {
                        name: "step_two".into(),
                        arguments: r#"{"b":2}"#.into(),
                    },
                },
            ]),
            tool_call_id: None,
            name: None,
            refusal: None,
            provider_blocks: None,
        };
        let tool_one = ChatMessage {
            role: "tool".into(),
            content: Some(MessageContent::Text(r#"{"ok":true,"step":1}"#.into())),
            tool_calls: None,
            tool_call_id: Some("toolu_1".into()),
            name: Some("step_one".into()),
            refusal: None,
            provider_blocks: None,
        };
        let tool_two = ChatMessage {
            role: "tool".into(),
            content: Some(MessageContent::Text(r#"{"ok":true,"step":2}"#.into())),
            tool_calls: None,
            tool_call_id: Some("toolu_2".into()),
            name: Some("step_two".into()),
            refusal: None,
            provider_blocks: None,
        };
        let boundary_user = ChatMessage {
            role: "user".into(),
            content: Some(MessageContent::Parts(vec![
                ContentPart::Text {
                    text: "screenshot after tools".into(),
                },
                ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: "https://example.com/screen.png".into(),
                        detail: None,
                    },
                },
            ])),
            tool_calls: None,
            tool_call_id: None,
            name: None,
            refusal: None,
            provider_blocks: None,
        };

        let (_, mapped) = map_messages(&[
            ChatMessage::text("user", "start"),
            assistant_tool_use,
            tool_one,
            tool_two,
            boundary_user,
        ]);

        assert_eq!(
            mapped.len(),
            3,
            "adjacent tool and user messages must coalesce into one user entry: {mapped:?}"
        );
        assert_eq!(mapped[0]["role"].as_str(), Some("user"));
        assert_eq!(mapped[1]["role"].as_str(), Some("assistant"));
        assert_eq!(mapped[2]["role"].as_str(), Some("user"));

        let blocks = mapped[2]["content"]
            .as_array()
            .or_fail_with("merged user content array");
        assert_eq!(blocks.len(), 4);
        assert_eq!(blocks[0]["type"].as_str(), Some("tool_result"));
        assert_eq!(blocks[0]["tool_use_id"].as_str(), Some("toolu_1"));
        assert_eq!(blocks[1]["type"].as_str(), Some("tool_result"));
        assert_eq!(blocks[1]["tool_use_id"].as_str(), Some("toolu_2"));
        assert_eq!(blocks[2]["type"].as_str(), Some("text"));
        assert_eq!(blocks[2]["text"].as_str(), Some("screenshot after tools"));
        assert_eq!(blocks[3]["type"].as_str(), Some("image"));
    }

    #[test]
    fn user_before_tool_still_orders_tool_result_first_and_coalesces_consecutive_users() {
        let assistant_tool_use = ChatMessage {
            role: "assistant".into(),
            content: None,
            tool_calls: Some(vec![ToolCall {
                id: "toolu_1".into(),
                kind: "function".into(),
                function: FunctionCall {
                    name: "echo".into(),
                    arguments: "{}".into(),
                },
            }]),
            tool_call_id: None,
            name: None,
            refusal: None,
            provider_blocks: None,
        };
        let tool_msg = ChatMessage {
            role: "tool".into(),
            content: Some(MessageContent::Text("done".into())),
            tool_calls: None,
            tool_call_id: Some("toolu_1".into()),
            name: Some("echo".into()),
            refusal: None,
            provider_blocks: None,
        };

        let (_, mapped) = map_messages(&[
            ChatMessage::text("user", "first"),
            ChatMessage::text("user", "second"),
            assistant_tool_use,
            ChatMessage::text("user", "note"),
            tool_msg,
        ]);

        assert_eq!(mapped.len(), 3);
        let first_blocks = mapped[0]["content"]
            .as_array()
            .or_fail_with("coalesced initial user blocks");
        assert_eq!(first_blocks.len(), 2);
        assert_eq!(first_blocks[0]["text"].as_str(), Some("first"));
        assert_eq!(first_blocks[1]["text"].as_str(), Some("second"));

        let last_blocks = mapped[2]["content"]
            .as_array()
            .or_fail_with("coalesced tool+user blocks");
        assert_eq!(last_blocks.len(), 2);
        assert_eq!(last_blocks[0]["type"].as_str(), Some("tool_result"));
        assert_eq!(last_blocks[0]["tool_use_id"].as_str(), Some("toolu_1"));
        assert_eq!(last_blocks[1]["type"].as_str(), Some("text"));
        assert_eq!(last_blocks[1]["text"].as_str(), Some("note"));
    }

    #[test]
    fn user_image_data_url_maps_to_base64_and_http_urls_keep_url_source() {
        use crate::openai::ImageUrl;

        let msg = ChatMessage {
            role: "user".into(),
            content: Some(MessageContent::Parts(vec![
                ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: "data:image/png;base64,aW1hZ2U=".into(),
                        detail: None,
                    },
                },
                ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: "https://example.com/photo.jpg".into(),
                        detail: None,
                    },
                },
                ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: "http://example.com/plain.png".into(),
                        detail: None,
                    },
                },
            ])),
            tool_calls: None,
            tool_call_id: None,
            name: None,
            refusal: None,
            provider_blocks: None,
        };

        let content = map_user_content(&msg);
        let blocks = content.as_array().or_fail_with("multipart blocks");
        assert_eq!(blocks.len(), 3);
        assert_eq!(
            blocks[0],
            json!({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": "aW1hZ2U=",
                }
            })
        );
        assert_eq!(
            blocks[1],
            json!({
                "type": "image",
                "source": {
                    "type": "url",
                    "url": "https://example.com/photo.jpg",
                }
            })
        );
        assert_eq!(
            blocks[2],
            json!({
                "type": "image",
                "source": {
                    "type": "url",
                    "url": "http://example.com/plain.png",
                }
            })
        );
    }

    #[test]
    fn build_chat_request_bytes_matches_build_chat_request() {
        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::Anthropic, "sk-ant-test");
        let model_ref = ModelRef {
            provider: ProviderId::Anthropic,
            capability: None,
            model: "claude-sonnet-4-20250514".into(),
            raw: "anthropic:claude-sonnet-4-20250514".into(),
        };
        let options = ChatOptions {
            system_prompt_blocks: Some(vec![SystemPromptBlock::cached("base")]),
            temperature: Some(0.5),
            reasoning_effort: Some("medium".into()),
            extra_json: Some(json!({"metadata": {"user_id": "u1"}})),
            ..Default::default()
        };
        let specs = vec![ToolSpec {
            name: "echo".into(),
            description: Some("echo text".into()),
            parameters_schema: json!({"type": "object"}),
            static_tool: false,
        }];
        let messages = vec![
            ChatMessage::text("user", "hi"),
            ChatMessage {
                role: "assistant".into(),
                content: Some(MessageContent::Text("calling".into())),
                tool_calls: Some(vec![ToolCall {
                    id: "call_1".into(),
                    kind: "function".into(),
                    function: FunctionCall {
                        name: "echo".into(),
                        arguments: r#"{"text":"hi"}"#.into(),
                    },
                }]),
                tool_call_id: None,
                name: None,
                refusal: None,
                provider_blocks: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: Some(MessageContent::Text("ok".into())),
                tool_calls: None,
                tool_call_id: Some("call_1".into()),
                name: None,
                refusal: None,
                provider_blocks: None,
            },
        ];
        let ctx = ProviderRequestContext {
            model_ref: &model_ref,
            credentials: &creds,
            messages: &messages,
            tools: Some(&specs),
            chat_tools: None,
            chat_tools_raw: None,
            stream: true,
            options: &options,
        };
        let provider = AnthropicProvider::new();
        let req = provider.build_chat_request(&ctx);
        let req_bytes = provider.build_chat_request_bytes(&ctx);
        let parsed: Value = serde_json::from_slice(&req_bytes.body).or_fail();
        assert_eq!(parsed, req.body);
    }

    #[test]
    fn parse_chat_response_bytes_matches_parse_chat_response() {
        let raw = br#"{"id":"m1","content":[{"type":"thinking","thinking":"hmm","signature":"sig1"},{"type":"text","text":"done"}],"stop_reason":"end_turn","usage":{"input_tokens":10,"output_tokens":5,"cache_read_input_tokens":4}}"#;
        let val: Value = serde_json::from_slice(raw).or_fail();
        let provider = AnthropicProvider::new();
        let a = provider.parse_chat_response(&val).or_fail();
        let b = provider.parse_chat_response_bytes(raw).or_fail();
        assert_eq!(a.content, b.content);
        assert_eq!(a.finish_reason, b.finish_reason);
        assert_eq!(a.stop_reason, b.stop_reason);
        assert_eq!(a.provider_blocks, b.provider_blocks);
    }
}

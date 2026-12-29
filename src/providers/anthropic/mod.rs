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

mod block_system;
mod message;
mod part;
mod types;

pub(super) use block_system::has_cached_blocks;
use block_system::{
    build_system_payload, build_system_ref, build_tools, build_tools_ref, responses_system,
};
#[cfg(test)]
use block_system::{map_user_content, system_blocks_to_json};
use message::{map_messages, map_messages_ref, mark_last_message, mark_last_message_ref};
pub(super) use part::EPHEMERAL_CACHE_CONTROL;
use part::{anthropic_supports_sampling_params, apply_thinking_and_extra};
use types::{
    AnthropicChatRequestRef, AnthropicContentBlock, AnthropicThinkingRef, AnthropicUsage,
    CachePlan, usage_from_anthropic,
};
pub(super) use types::{CacheControlRef, full_input_tokens};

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

#[cfg(test)]
mod tests;

//! OpenAI-compatible chat API (OpenAI, Groq, xAI, OpenRouter, RunInfra, Vercel, Amazon Bedrock).

use std::collections::HashMap;

use secrecy::ExposeSecret;
use serde::Deserialize;
use serde::Serialize;
use serde_json::{Value, json};

use crate::chat::reasoning::{normalize_reasoning_effort_str, supports_chat_sampling_params};
use crate::http::join_base_url;
use crate::openai::{
    ChatCompletionResponse, ChatTool, MessageContent, OpenAiWireMessage, ReasoningTrace,
    ResponseFormat, StopSequence, StreamOptions, ToolCall, ToolChoice, openai_wire_messages_ref,
    provider_blocks_from_chat_json, reasoning_items_from_output,
};

use super::adapter::{
    LlmProvider, NormalizedCompletion, NormalizedResponse, ProviderParseError, ProviderRequest,
    ProviderRequestBytes, ProviderRequestContext, ProviderResponsesBody,
    ProviderResponsesBytesContext, ProviderResponsesContext, encode_request_bytes,
    encode_request_value,
};
use super::anthropic::{CacheControlRef, EPHEMERAL_CACHE_CONTROL, has_cached_blocks};
use super::credentials::api_key_id;
use super::model_ref::wire_model_id;
use super::provider_id::ProviderId;
use super::rate_limit::RateLimitKey;

type ChatExtraPrep = (
    Option<String>,
    Option<StreamOptions>,
    HashMap<String, Value>,
    Option<u32>,
    bool,
);

#[derive(Debug, Clone, Copy)]
pub struct OpenAiCompatProvider {
    provider: ProviderId,
}

impl OpenAiCompatProvider {
    #[must_use]
    pub fn new(provider: ProviderId) -> Self {
        Self { provider }
    }

    fn build_chat_meta(
        &self,
        ctx: &ProviderRequestContext<'_>,
    ) -> (
        String,
        Vec<(String, String)>,
        bool,
        String,
        super::rate_limit::RateLimitKey,
    ) {
        let uses_gateway = ctx.credentials.uses_gateway();
        let base_url = ctx.credentials.base_url_for(ctx.model_ref.provider);
        let url = join_base_url(&base_url, "/v1/chat/completions");
        let api_key = ctx
            .credentials
            .key_for(ctx.model_ref.provider)
            .unwrap_or_else(|err| panic!("credentials checked before build: {err}"));
        let auth = format!("Bearer {}", api_key.expose_secret());
        let mut headers = vec![
            ("Authorization".to_string(), auth),
            ("Content-Type".to_string(), "application/json".to_string()),
        ];
        if !uses_gateway
            && ctx.model_ref.provider == ProviderId::Xai
            && let Some(key) = &ctx.options.prompt_cache_key
        {
            headers.push(("x-grok-conv-id".to_string(), key.clone()));
        }
        if !uses_gateway {
            append_client_request_id(
                self.provider,
                &mut headers,
                ctx.options.request_id.as_deref(),
            );
        }
        let wire_model = wire_model_id(ctx.model_ref, &base_url, ctx.model_ref.provider);
        let rate_limit_key = RateLimitKey {
            provider: ctx.model_ref.provider,
            key_id: api_key_id(&api_key),
        };
        (url, headers, uses_gateway, wire_model, rate_limit_key)
    }

    fn prepare_chat_extra(
        &self,
        ctx: &ProviderRequestContext<'_>,
        uses_gateway: bool,
    ) -> ChatExtraPrep {
        let options = ctx.options;
        let reasoning_effort =
            resolve_reasoning_effort(self.provider, &ctx.model_ref.model, options, uses_gateway);

        let stream_options = if ctx.stream {
            Some(StreamOptions {
                include_usage: Some(true),
                include_obfuscation: None,
            })
        } else {
            None
        };

        let mut extra = HashMap::new();
        if self.supports_prompt_cache_key()
            && let Some(key) = &options.prompt_cache_key
        {
            extra.insert("prompt_cache_key".to_string(), json!(key));
        }
        if !uses_gateway && self.provider.exposes_generation_cost() {
            extra.insert("usage".to_string(), json!({ "include": true }));
        }
        if let Some(marker) = self.cache_control(ctx.model_ref, options) {
            extra.insert("cache_control".to_string(), encode_request_value(&marker));
        }
        let mut max_completion_tokens = options.max_completion_tokens;
        if !uses_gateway
            && self.provider.uses_legacy_max_tokens()
            && let Some(max) = max_completion_tokens.take()
        {
            extra.insert("max_tokens".to_string(), json!(max));
        }

        let sampling = supports_chat_sampling_params(&ctx.model_ref.model)
            && supports_chat_sampling_params(&ctx.model_ref.raw);

        (
            reasoning_effort,
            stream_options,
            extra,
            max_completion_tokens,
            sampling,
        )
    }

    /// OpenRouter caches Claude prompts only on request. The top-level marker
    /// moves the breakpoint to the last block and survives a gateway hop.
    fn cache_control(
        &self,
        model_ref: &super::model_ref::ModelRef,
        options: &crate::chat::ChatOptions,
    ) -> Option<CacheControlRef> {
        let claude = model_ref
            .model
            .trim_start_matches('~')
            .starts_with("anthropic/");
        (self.provider == ProviderId::OpenRouter && claude && has_cached_blocks(options))
            .then_some(EPHEMERAL_CACHE_CONTROL)
    }

    fn build_responses_meta(
        &self,
        model_ref: &super::model_ref::ModelRef,
        credentials: &super::credentials::ProviderCredentials,
        options: &crate::chat::ChatOptions,
    ) -> (
        String,
        Vec<(String, String)>,
        String,
        super::rate_limit::RateLimitKey,
    ) {
        let uses_gateway = credentials.uses_gateway();
        let base_url = credentials.base_url_for(model_ref.provider);
        let url = join_base_url(&base_url, "/v1/responses");
        let api_key = credentials
            .key_for(model_ref.provider)
            .unwrap_or_else(|err| panic!("credentials checked before build: {err}"));
        let auth = format!("Bearer {}", api_key.expose_secret());
        let mut headers = vec![
            ("Authorization".to_string(), auth),
            ("Content-Type".to_string(), "application/json".to_string()),
        ];
        if !uses_gateway
            && model_ref.provider == ProviderId::Xai
            && let Some(key) = options.prompt_cache_key.as_ref()
        {
            headers.push(("x-grok-conv-id".to_string(), key.clone()));
        }
        if !uses_gateway {
            append_client_request_id(self.provider, &mut headers, options.request_id.as_deref());
        }
        let wire_model = wire_model_id(model_ref, &base_url, model_ref.provider);
        let rate_limit_key = RateLimitKey {
            provider: model_ref.provider,
            key_id: api_key_id(&api_key),
        };
        (url, headers, wire_model, rate_limit_key)
    }
}

impl LlmProvider for OpenAiCompatProvider {
    fn provider_id(&self) -> ProviderId {
        self.provider
    }

    fn build_chat_request(&self, ctx: &ProviderRequestContext<'_>) -> ProviderRequest {
        let (url, headers, uses_gateway, wire_model, rate_limit_key) = self.build_chat_meta(ctx);
        let tools_owned: Option<Vec<ChatTool>> = if ctx.chat_tools.is_some() {
            None
        } else {
            ctx.tools.map(|specs| {
                specs
                    .iter()
                    .map(|s| ChatTool::from(s.clone()))
                    .collect::<Vec<ChatTool>>()
            })
        };
        let tools_ref: Option<ToolsField<'_>> =
            ctx.chat_tools_raw.map(ToolsField::Raw).or_else(|| {
                ctx.chat_tools
                    .or(tools_owned.as_deref())
                    .map(ToolsField::Slice)
            });
        let (reasoning_effort, stream_options, extra, max_completion_tokens, sampling) =
            self.prepare_chat_extra(ctx, uses_gateway);
        let options = ctx.options;
        let wire_messages = openai_wire_messages_ref(ctx.messages);
        let req_ref = ChatCompletionRequestRef {
            model: &wire_model,
            messages: &wire_messages,
            tools: tools_ref,
            tool_choice: options.tool_choice.as_ref(),
            parallel_tool_calls: options.parallel_tool_calls,
            temperature: sampling.then_some(options.temperature).flatten(),
            top_p: sampling.then_some(options.top_p).flatten(),
            n: options.n,
            max_completion_tokens,
            presence_penalty: sampling.then_some(options.presence_penalty).flatten(),
            frequency_penalty: sampling.then_some(options.frequency_penalty).flatten(),
            stop: options.stop.as_ref(),
            response_format: options.response_format.as_ref(),
            logprobs: options.logprobs,
            top_logprobs: options.top_logprobs,
            seed: options.seed,
            store: options.store,
            service_tier: options.service_tier.as_deref(),
            stream: ctx.stream.then_some(true),
            stream_options: stream_options.as_ref(),
            reasoning_effort: reasoning_effort.as_deref(),
            extra: &extra,
            extra_json: None,
        };

        let mut body = encode_request_value(&req_ref);
        if let Some(extra) = &options.extra_json {
            merge_extra_json(&mut body, extra);
        }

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
        let (url, headers, uses_gateway, wire_model, rate_limit_key) = self.build_chat_meta(ctx);
        let tools_owned: Option<Vec<ChatTool>> =
            if ctx.chat_tools_raw.is_some() || ctx.chat_tools.is_some() {
                None
            } else {
                ctx.tools.map(|specs| {
                    specs
                        .iter()
                        .map(|s| ChatTool::from(s.clone()))
                        .collect::<Vec<ChatTool>>()
                })
            };
        let tools_ref: Option<ToolsField<'_>> = if let Some(raw) = ctx.chat_tools_raw {
            Some(ToolsField::Raw(raw))
        } else if let Some(chat_tools) = ctx.chat_tools {
            Some(ToolsField::Slice(chat_tools))
        } else {
            tools_owned.as_deref().map(ToolsField::Slice)
        };
        let (reasoning_effort, stream_options, mut extra, max_completion_tokens, sampling) =
            self.prepare_chat_extra(ctx, uses_gateway);
        let options = ctx.options;
        let wire_messages = openai_wire_messages_ref(ctx.messages);

        let extra_map = options
            .extra_json
            .as_ref()
            .and_then(|v| v.as_object())
            .filter(|m| !m.is_empty());
        let overrides_required =
            extra_map.is_some_and(|m| m.contains_key("model") || m.contains_key("messages"));

        let body = if let Some(extra_map) = extra_map
            && !overrides_required
        {
            for k in extra_map.keys() {
                extra.remove(k);
            }
            let omit = |key: &str| !extra_map.contains_key(key);
            let req_ref = ChatCompletionRequestRef {
                model: &wire_model,
                messages: &wire_messages,
                tools: omit("tools").then_some(tools_ref).flatten(),
                tool_choice: omit("tool_choice")
                    .then_some(options.tool_choice.as_ref())
                    .flatten(),
                parallel_tool_calls: omit("parallel_tool_calls")
                    .then_some(options.parallel_tool_calls)
                    .flatten(),
                temperature: omit("temperature")
                    .then(|| sampling.then_some(options.temperature).flatten())
                    .flatten(),
                top_p: omit("top_p")
                    .then(|| sampling.then_some(options.top_p).flatten())
                    .flatten(),
                n: omit("n").then_some(options.n).flatten(),
                max_completion_tokens: omit("max_completion_tokens")
                    .then_some(max_completion_tokens)
                    .flatten(),
                presence_penalty: omit("presence_penalty")
                    .then(|| sampling.then_some(options.presence_penalty).flatten())
                    .flatten(),
                frequency_penalty: omit("frequency_penalty")
                    .then(|| sampling.then_some(options.frequency_penalty).flatten())
                    .flatten(),
                stop: omit("stop").then_some(options.stop.as_ref()).flatten(),
                response_format: omit("response_format")
                    .then_some(options.response_format.as_ref())
                    .flatten(),
                logprobs: omit("logprobs").then_some(options.logprobs).flatten(),
                top_logprobs: omit("top_logprobs")
                    .then_some(options.top_logprobs)
                    .flatten(),
                seed: omit("seed").then_some(options.seed).flatten(),
                store: omit("store").then_some(options.store).flatten(),
                service_tier: omit("service_tier")
                    .then_some(options.service_tier.as_deref())
                    .flatten(),
                stream: omit("stream").then(|| ctx.stream.then_some(true)).flatten(),
                stream_options: omit("stream_options")
                    .then_some(stream_options.as_ref())
                    .flatten(),
                reasoning_effort: omit("reasoning_effort")
                    .then_some(reasoning_effort.as_deref())
                    .flatten(),
                extra: &extra,
                extra_json: Some(extra_map),
            };
            encode_request_bytes(&req_ref)
        } else {
            let req_ref = ChatCompletionRequestRef {
                model: &wire_model,
                messages: &wire_messages,
                tools: tools_ref,
                tool_choice: options.tool_choice.as_ref(),
                parallel_tool_calls: options.parallel_tool_calls,
                temperature: sampling.then_some(options.temperature).flatten(),
                top_p: sampling.then_some(options.top_p).flatten(),
                n: options.n,
                max_completion_tokens,
                presence_penalty: sampling.then_some(options.presence_penalty).flatten(),
                frequency_penalty: sampling.then_some(options.frequency_penalty).flatten(),
                stop: options.stop.as_ref(),
                response_format: options.response_format.as_ref(),
                logprobs: options.logprobs,
                top_logprobs: options.top_logprobs,
                seed: options.seed,
                store: options.store,
                service_tier: options.service_tier.as_deref(),
                stream: ctx.stream.then_some(true),
                stream_options: stream_options.as_ref(),
                reasoning_effort: reasoning_effort.as_deref(),
                extra: &extra,
                extra_json: None,
            };
            if let Some(extra_json) = &options.extra_json
                && overrides_required
            {
                let mut val = encode_request_value(&req_ref);
                merge_extra_json(&mut val, extra_json);
                encode_request_bytes(&val)
            } else {
                encode_request_bytes(&req_ref)
            }
        };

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
        let response = ChatCompletionResponse::deserialize(json)?;
        let choice = response
            .choices
            .first()
            .ok_or_else(|| ProviderParseError::InvalidResponse("no choices".into()))?;
        let msg = &choice.message;
        let content = msg
            .content
            .as_ref()
            .and_then(|c| c.as_text().map(str::to_string));
        let tool_calls = msg.tool_calls.clone().unwrap_or_default();
        let usage = response.usage.as_ref().map(crate::usage::usage_from_compat);
        Ok(NormalizedCompletion {
            content,
            tool_calls,
            usage,
            finish_reason: choice.finish_reason.clone(),
            stop_reason: None,
            provider_blocks: provider_blocks_from_chat_json(json),
        })
    }

    fn parse_chat_response_bytes(
        &self,
        bytes: &[u8],
    ) -> Result<NormalizedCompletion, ProviderParseError> {
        let mut response: OpenAiChatResponseEnvelope = serde_json::from_slice(bytes)?;
        let mut choice = response
            .choices
            .drain(..)
            .next()
            .ok_or_else(|| ProviderParseError::InvalidResponse("no choices".into()))?;
        let content = choice
            .message
            .content
            .as_ref()
            .and_then(|c| c.as_text().map(str::to_string));
        let tool_calls = choice.message.tool_calls.take().unwrap_or_default();
        let usage = response.usage.as_ref().map(crate::usage::usage_from_compat);
        let mut trace = ReasoningTrace::default();
        trace.observe_message_fields(
            choice.message.reasoning_content,
            choice.message.reasoning,
            choice.message.reasoning_details,
        );
        Ok(NormalizedCompletion {
            content,
            tool_calls,
            usage,
            finish_reason: choice.finish_reason,
            stop_reason: None,
            provider_blocks: trace.to_provider_blocks(),
        })
    }

    fn build_responses_request(&self, ctx: &ProviderResponsesContext<'_>) -> ProviderRequest {
        let (url, headers, wire_model, rate_limit_key) =
            self.build_responses_meta(ctx.model_ref, ctx.credentials, ctx.options);

        let mut body = ctx.body.clone();
        if let Some(obj) = body.as_object_mut() {
            obj.insert("model".to_string(), json!(wire_model));
            if ctx.stream {
                obj.insert("stream".to_string(), json!(true));
            }
            if let Some(marker) = self.cache_control(ctx.model_ref, ctx.options) {
                obj.entry("cache_control")
                    .or_insert_with(|| encode_request_value(&marker));
            }
        }

        ProviderRequest {
            url,
            headers,
            body,
            rate_limit_key,
            model_ref: ctx.model_ref.clone(),
            bare_model: ctx.model_ref.model.clone(),
        }
    }

    fn build_responses_request_bytes(
        &self,
        ctx: &ProviderResponsesBytesContext<'_>,
    ) -> ProviderRequestBytes {
        let spec = match &ctx.body {
            ProviderResponsesBody::Value(val) => {
                let req = self.build_responses_request(&ProviderResponsesContext {
                    model_ref: ctx.model_ref,
                    credentials: ctx.credentials,
                    body: val,
                    messages: ctx.messages,
                    tools: ctx.tools,
                    stream: ctx.stream,
                    options: ctx.options,
                });
                let mut shaped_body = req.body;
                if let Some(obj) = shaped_body.as_object_mut() {
                    if !self.supports_previous_response_id() {
                        obj.remove("previous_response_id");
                        obj.remove("store");
                    }
                    if !self.supports_prompt_cache_key() {
                        obj.remove("prompt_cache_key");
                    }
                }
                let body = encode_request_bytes(&shaped_body);
                return ProviderRequestBytes {
                    url: req.url,
                    headers: req.headers,
                    body,
                    rate_limit_key: req.rate_limit_key,
                };
            }
            ProviderResponsesBody::Structured(spec) => spec,
        };

        let (url, headers, wire_model, rate_limit_key) =
            self.build_responses_meta(ctx.model_ref, ctx.credentials, ctx.options);
        let allow_prev_id = self.supports_previous_response_id();
        let allow_cache_key = self.supports_prompt_cache_key();
        let cache_control = self.cache_control(ctx.model_ref, ctx.options);

        let extra_map = ctx
            .options
            .extra_json
            .as_ref()
            .and_then(|v| v.as_object())
            .filter(|m| !m.is_empty());
        let overrides_required =
            extra_map.is_some_and(|m| m.contains_key("model") || m.contains_key("input"));

        let body = if let Some(extra_map) = extra_map
            && !overrides_required
        {
            let omit = |key: &str| !extra_map.contains_key(key);
            let req_ref = ResponseCreateRequestBytesRef {
                model: &wire_model,
                input: spec.input,
                instructions: omit("instructions").then_some(spec.instructions).flatten(),
                tools: omit("tools").then_some(spec.tools).flatten(),
                stream: omit("stream").then(|| ctx.stream.then_some(true)).flatten(),
                previous_response_id: (allow_prev_id && omit("previous_response_id"))
                    .then_some(spec.previous_response_id)
                    .flatten(),
                tool_choice: omit("tool_choice").then_some(spec.tool_choice).flatten(),
                reasoning: omit("reasoning").then_some(spec.reasoning).flatten(),
                prompt_cache_key: (allow_cache_key && omit("prompt_cache_key"))
                    .then_some(spec.prompt_cache_key)
                    .flatten(),
                cache_control: omit("cache_control").then_some(cache_control).flatten(),
                extra_json: Some(FilteredExtraMap {
                    map: extra_map,
                    strip_prev_id_and_store: !allow_prev_id,
                    strip_prompt_cache_key: !allow_cache_key,
                }),
            };
            encode_request_bytes(&req_ref)
        } else {
            let req_ref = ResponseCreateRequestBytesRef {
                model: &wire_model,
                input: spec.input,
                instructions: spec.instructions,
                tools: spec.tools,
                stream: ctx.stream.then_some(true),
                previous_response_id: allow_prev_id.then_some(spec.previous_response_id).flatten(),
                tool_choice: spec.tool_choice,
                reasoning: spec.reasoning,
                prompt_cache_key: allow_cache_key.then_some(spec.prompt_cache_key).flatten(),
                cache_control,
                extra_json: None,
            };
            if let Some(extra_json) = &ctx.options.extra_json
                && overrides_required
            {
                let mut val = encode_request_value(&req_ref);
                merge_extra_json(&mut val, extra_json);
                if let Some(obj) = val.as_object_mut() {
                    if !allow_prev_id {
                        obj.remove("previous_response_id");
                        obj.remove("store");
                    }
                    if !allow_cache_key {
                        obj.remove("prompt_cache_key");
                    }
                }
                encode_request_bytes(&val)
            } else {
                encode_request_bytes(&req_ref)
            }
        };

        ProviderRequestBytes {
            url,
            headers,
            body,
            rate_limit_key,
        }
    }

    fn parse_responses_response(
        &self,
        json: &Value,
    ) -> Result<NormalizedResponse, ProviderParseError> {
        let id = json
            .get("id")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string();
        let output = json.get("output").cloned().unwrap_or_else(|| json!([]));
        let usage = json.get("usage").map(|u| {
            let input = u.get("input_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            let output_tokens = u.get("output_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            let total =
                u.get("total_tokens")
                    .and_then(|x| x.as_u64())
                    .unwrap_or(u64::from(input) + u64::from(output_tokens)) as u32;
            let cached = crate::usage::cached_tokens_from_usage_json(u);
            let mut usage = crate::usage::usage_from_breakdown(crate::usage::UsageBreakdown {
                prompt_tokens: input,
                completion_tokens: output_tokens,
                total_tokens: Some(total),
                cached_tokens: cached,
                reasoning_tokens: None,
            });
            usage.cost_usd = crate::costing::billed_cost_usd_from_usage_json(u);
            usage
        });
        Ok(NormalizedResponse {
            id,
            output,
            usage,
            provider_blocks: json.get("output").and_then(reasoning_items_from_output),
        })
    }

    fn supports_previous_response_id(&self) -> bool {
        matches!(self.provider, ProviderId::OpenAi | ProviderId::Xai)
    }

    fn supports_file_upload(&self) -> bool {
        matches!(self.provider, ProviderId::OpenAi | ProviderId::Xai)
    }
}

fn resolve_reasoning_effort(
    provider: ProviderId,
    model: &str,
    options: &crate::chat::ChatOptions,
    uses_gateway: bool,
) -> Option<String> {
    let effort = options.reasoning_effort.as_ref()?;
    normalize_reasoning_effort_str(model, effort).or_else(|| {
        (uses_gateway || provider.passthrough_reasoning_effort()).then(|| effort.clone())
    })
}

fn append_client_request_id(
    provider: ProviderId,
    headers: &mut Vec<(String, String)>,
    request_id: Option<&str>,
) {
    if !provider.requires_client_request_id() {
        return;
    }
    let id = request_id
        .filter(|id| !id.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
    headers.push(("X-Client-Request-Id".to_string(), id));
}

fn merge_extra_json(body: &mut Value, extra: &Value) {
    if let (Value::Object(body_map), Value::Object(extra_map)) = (body, extra) {
        for (k, v) in extra_map {
            body_map.insert(k.clone(), v.clone());
        }
    }
}

#[derive(Deserialize)]
struct OpenAiChatResponseEnvelope {
    choices: Vec<OpenAiChatChoiceEnvelope>,
    #[serde(default)]
    usage: Option<crate::openai::Usage>,
}

#[derive(Deserialize)]
struct OpenAiChatChoiceEnvelope {
    message: OpenAiChatMessageEnvelope,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct OpenAiChatMessageEnvelope {
    #[serde(default)]
    content: Option<MessageContent>,
    #[serde(default)]
    tool_calls: Option<Vec<ToolCall>>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning: Option<Value>,
    #[serde(default)]
    reasoning_details: Option<Vec<Value>>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum ToolsField<'a> {
    Raw(&'a serde_json::value::RawValue),
    Slice(&'a [ChatTool]),
}

#[derive(Serialize)]
struct ChatCompletionRequestRef<'a> {
    model: &'a str,
    messages: &'a [OpenAiWireMessage<'a>],
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<ToolsField<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<&'a ToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    parallel_tool_calls: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    n: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_completion_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    presence_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    frequency_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop: Option<&'a StopSequence>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<&'a ResponseFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    logprobs: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_logprobs: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    store: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    service_tier: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream_options: Option<&'a StreamOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<&'a str>,
    #[serde(flatten)]
    extra: &'a HashMap<String, Value>,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    extra_json: Option<&'a serde_json::Map<String, Value>>,
}

struct FilteredExtraMap<'a> {
    map: &'a serde_json::Map<String, Value>,
    strip_prev_id_and_store: bool,
    strip_prompt_cache_key: bool,
}

impl Serialize for FilteredExtraMap<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut ser = serializer.serialize_map(None)?;
        for (k, v) in self.map {
            if self.strip_prev_id_and_store && (k == "previous_response_id" || k == "store") {
                continue;
            }
            if self.strip_prompt_cache_key && k == "prompt_cache_key" {
                continue;
            }
            ser.serialize_entry(k, v)?;
        }
        ser.end()
    }
}

#[derive(Serialize)]
struct ResponseCreateRequestBytesRef<'a> {
    model: &'a str,
    input: &'a crate::responses::ResponseInput,
    #[serde(skip_serializing_if = "Option::is_none")]
    instructions: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<&'a [crate::responses::ResponseTool]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    previous_response_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<&'a ToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<&'a crate::responses::ResponseReasoning>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_cache_key: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_control: Option<CacheControlRef>,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    extra_json: Option<FilteredExtraMap<'a>>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::{ChatOptions, SystemPromptBlock};
    use crate::fixture::Fixture as _;
    use crate::openai::ChatMessage;
    use crate::providers::adapter::ProviderResponsesContext;
    use crate::providers::credentials::ProviderCredentials;
    use crate::providers::model_ref::ModelRef;

    fn openrouter_bodies(model: &str, options: &ChatOptions) -> Vec<Value> {
        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::OpenRouter, "or-test");
        let model_ref = ModelRef {
            provider: ProviderId::OpenRouter,
            capability: None,
            model: model.into(),
            raw: format!("openrouter:{model}"),
        };
        let provider = OpenAiCompatProvider::new(ProviderId::OpenRouter);
        let messages = [ChatMessage::text("user", "hi")];
        let ctx = ProviderRequestContext {
            model_ref: &model_ref,
            credentials: &creds,
            messages: &messages,
            tools: None,
            chat_tools: None,
            chat_tools_raw: None,
            stream: false,
            options,
        };
        let input = crate::responses::ResponseInput::Text("hi".into());
        let structured = provider.build_responses_request_bytes(&ProviderResponsesBytesContext {
            model_ref: &model_ref,
            credentials: &creds,
            body: ProviderResponsesBody::Structured(
                crate::providers::adapter::ResponseRequestSpec {
                    input: &input,
                    instructions: Some("base"),
                    tools: None,
                    previous_response_id: None,
                    tool_choice: None,
                    reasoning: None,
                    prompt_cache_key: None,
                },
            ),
            messages: &messages,
            tools: None,
            stream: false,
            options,
        });
        let body = json!({"input": "hi"});
        let value = provider.build_responses_request(&ProviderResponsesContext {
            model_ref: &model_ref,
            credentials: &creds,
            body: &body,
            messages: &messages,
            tools: None,
            stream: false,
            options,
        });
        vec![
            provider.build_chat_request(&ctx).body,
            serde_json::from_slice(&provider.build_chat_request_bytes(&ctx).body).or_fail(),
            serde_json::from_slice(&structured.body).or_fail(),
            value.body,
        ]
    }

    #[test]
    fn openrouter_claude_requests_enable_prompt_caching() {
        let mut options = ChatOptions {
            system_prompt_blocks: Some(vec![SystemPromptBlock::cached("base")]),
            ..Default::default()
        };
        for extra in [None, Some(json!({"top_k": 40}))] {
            options.extra_json = extra;
            for body in openrouter_bodies("anthropic/claude-sonnet-4", &options) {
                assert_eq!(body["cache_control"], json!({"type": "ephemeral"}));
            }
            for body in openrouter_bodies("openai/gpt-5", &options) {
                assert!(body.get("cache_control").is_none());
            }
        }
        for body in openrouter_bodies("anthropic/claude-sonnet-4", &ChatOptions::default()) {
            assert!(body.get("cache_control").is_none());
        }
    }

    #[test]
    fn xai_chat_request_sets_conv_id_header_and_cache_key() {
        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::Xai, "xai-test");
        let model_ref = ModelRef {
            provider: ProviderId::Xai,
            capability: None,
            model: "grok-4.5".into(),
            raw: "xai:grok-4.5".into(),
        };
        let options = ChatOptions {
            prompt_cache_key: Some("session-abc".into()),
            system_prompt_blocks: Some(vec![SystemPromptBlock::cached("base")]),
            ..Default::default()
        };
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
        let req = OpenAiCompatProvider::new(ProviderId::Xai).build_chat_request(&ctx);
        assert!(
            req.headers
                .iter()
                .any(|(k, v)| k == "x-grok-conv-id" && v == "session-abc")
        );
        assert_eq!(
            req.body.get("prompt_cache_key").and_then(|v| v.as_str()),
            Some("session-abc")
        );
    }

    #[test]
    fn groq_chat_request_omits_prompt_cache_key() {
        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::Groq, "gsk-test");
        let model_ref = ModelRef {
            provider: ProviderId::Groq,
            capability: None,
            model: "openai/gpt-oss-120b".into(),
            raw: "groq:openai/gpt-oss-120b".into(),
        };
        let options = ChatOptions {
            prompt_cache_key: Some("session-abc".into()),
            ..Default::default()
        };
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
        let req = OpenAiCompatProvider::new(ProviderId::Groq).build_chat_request(&ctx);
        assert!(req.body.get("prompt_cache_key").is_none());
    }

    #[test]
    fn openrouter_chat_request_asks_for_usage_details() {
        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::OpenRouter, "or-test");
        let model_ref = ModelRef {
            provider: ProviderId::OpenRouter,
            capability: None,
            model: "deepseek/deepseek-v4.1-flash".into(),
            raw: "openrouter:deepseek/deepseek-v4.1-flash".into(),
        };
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
        let req = OpenAiCompatProvider::new(ProviderId::OpenRouter).build_chat_request(&ctx);
        assert_eq!(req.body.pointer("/usage/include"), Some(&json!(true)));
    }

    #[test]
    fn groq_supports_previous_response_id_is_false() {
        let provider = OpenAiCompatProvider::new(ProviderId::Groq);
        assert!(!provider.supports_previous_response_id());
    }

    #[test]
    fn xai_and_openai_support_previous_response_id() {
        assert!(OpenAiCompatProvider::new(ProviderId::Xai).supports_previous_response_id());
        assert!(OpenAiCompatProvider::new(ProviderId::OpenAi).supports_previous_response_id());
    }

    #[test]
    fn xai_responses_request_sets_conv_id_header() {
        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::Xai, "xai-test");
        let model_ref = ModelRef {
            provider: ProviderId::Xai,
            capability: None,
            model: "grok-4.5".into(),
            raw: "xai:grok-4.5".into(),
        };
        let options = ChatOptions {
            prompt_cache_key: Some("session-abc".into()),
            ..Default::default()
        };
        let body = json!({
            "model": "xai:grok-4.5",
            "input": "hi",
            "prompt_cache_key": "session-abc"
        });
        let ctx = ProviderResponsesContext {
            model_ref: &model_ref,
            credentials: &creds,
            body: &body,
            messages: &[ChatMessage::text("user", "hi")],
            tools: None,
            stream: false,
            options: &options,
        };
        let req = OpenAiCompatProvider::new(ProviderId::Xai).build_responses_request(&ctx);
        assert!(req.url.ends_with("/v1/responses"));
        assert!(
            req.headers
                .iter()
                .any(|(k, v)| k == "x-grok-conv-id" && v == "session-abc")
        );
        assert_eq!(
            req.body.get("model").and_then(|v| v.as_str()),
            Some("grok-4.5")
        );
    }

    #[test]
    fn responses_request_uses_bare_model_not_prefix() {
        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::Groq, "gsk-test");
        let model_ref = ModelRef {
            provider: ProviderId::Groq,
            capability: None,
            model: "llama-3.3-70b-versatile".into(),
            raw: "groq:llama-3.3-70b-versatile".into(),
        };
        let options = ChatOptions::default();
        let body = json!({"model": "groq:llama-3.3-70b-versatile", "input": "hi"});
        let ctx = ProviderResponsesContext {
            model_ref: &model_ref,
            credentials: &creds,
            body: &body,
            messages: &[ChatMessage::text("user", "hi")],
            tools: None,
            stream: false,
            options: &options,
        };
        let req = OpenAiCompatProvider::new(ProviderId::Groq).build_responses_request(&ctx);
        assert_eq!(
            req.body.get("model").and_then(|v| v.as_str()),
            Some("llama-3.3-70b-versatile")
        );
    }

    fn runinfra_chat_ctx<'a>(
        creds: &'a ProviderCredentials,
        model_ref: &'a ModelRef,
        messages: &'a [ChatMessage],
        options: &'a ChatOptions,
    ) -> ProviderRequestContext<'a> {
        ProviderRequestContext {
            model_ref,
            credentials: creds,
            messages,
            tools: None,
            chat_tools: None,
            chat_tools_raw: None,
            stream: false,
            options,
        }
    }

    #[test]
    fn runinfra_chat_request_sets_client_request_id_and_max_tokens() {
        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::RunInfra, "ri-test");
        let model_ref = ModelRef {
            provider: ProviderId::RunInfra,
            capability: None,
            model: "deepseek-v4-flash".into(),
            raw: "runinfra:deepseek-v4-flash".into(),
        };
        let options = ChatOptions {
            max_completion_tokens: Some(16384),
            reasoning_effort: Some("max".into()),
            request_id: Some("req-123".into()),
            ..Default::default()
        };
        let messages = [ChatMessage::text("user", "Hello")];
        let req = OpenAiCompatProvider::new(ProviderId::RunInfra)
            .build_chat_request(&runinfra_chat_ctx(&creds, &model_ref, &messages, &options));
        assert!(req.url.ends_with("/v1/chat/completions"));
        assert!(
            req.headers
                .iter()
                .any(|(k, v)| k == "X-Client-Request-Id" && v == "req-123")
        );
        assert_eq!(
            req.body.get("max_tokens").and_then(|v| v.as_u64()),
            Some(16384)
        );
        assert!(req.body.get("max_completion_tokens").is_none());
        assert_eq!(
            req.body.get("reasoning_effort").and_then(|v| v.as_str()),
            Some("max")
        );
        assert_eq!(
            req.body.get("model").and_then(|v| v.as_str()),
            Some("deepseek-v4-flash")
        );
    }

    #[test]
    fn runinfra_generates_client_request_id_when_missing() {
        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::RunInfra, "ri-test");
        let model_ref = ModelRef {
            provider: ProviderId::RunInfra,
            capability: None,
            model: "deepseek-v4-flash".into(),
            raw: "runinfra:deepseek-v4-flash".into(),
        };
        let options = ChatOptions::default();
        let messages = [ChatMessage::text("user", "Hello")];
        let req = OpenAiCompatProvider::new(ProviderId::RunInfra)
            .build_chat_request(&runinfra_chat_ctx(&creds, &model_ref, &messages, &options));
        let header = req
            .headers
            .iter()
            .find(|(k, _)| k == "X-Client-Request-Id")
            .map(|(_, v)| v.as_str());
        assert!(header.is_some_and(|v| !v.is_empty()));
    }

    #[test]
    fn vercel_chat_request_uses_openai_compat_and_bare_model() {
        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::Vercel, "vck-test");
        let model_ref = ModelRef {
            provider: ProviderId::Vercel,
            capability: None,
            model: "anthropic/claude-opus-5".into(),
            raw: "vercel:anthropic/claude-opus-5".into(),
        };
        let options = ChatOptions {
            max_completion_tokens: Some(4096),
            reasoning_effort: Some("medium".into()),
            ..Default::default()
        };
        let messages = [ChatMessage::text("user", "Hello")];
        let req = OpenAiCompatProvider::new(ProviderId::Vercel).build_chat_request(
            &ProviderRequestContext {
                model_ref: &model_ref,
                credentials: &creds,
                messages: &messages,
                tools: None,
                chat_tools: None,
                chat_tools_raw: None,
                stream: false,
                options: &options,
            },
        );
        assert_eq!(req.url, "https://ai-gateway.vercel.sh/v1/chat/completions");
        assert!(
            req.headers
                .iter()
                .any(|(k, v)| k == "Authorization" && v == "Bearer vck-test")
        );
        assert!(!req.headers.iter().any(|(k, _)| k == "X-Client-Request-Id"));
        assert_eq!(
            req.body
                .get("max_completion_tokens")
                .and_then(|v| v.as_u64()),
            Some(4096)
        );
        assert!(req.body.get("max_tokens").is_none());
        assert_eq!(
            req.body.get("reasoning_effort").and_then(|v| v.as_str()),
            Some("medium")
        );
        assert_eq!(
            req.body.get("model").and_then(|v| v.as_str()),
            Some("anthropic/claude-opus-5")
        );
    }

    #[test]
    fn bedrock_chat_request_uses_openai_runtime_and_keeps_model_colon() {
        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::Bedrock, "bedrock-test");
        let model_ref = ModelRef {
            provider: ProviderId::Bedrock,
            capability: None,
            model: "openai.gpt-oss-120b-1:0".into(),
            raw: "bedrock:openai.gpt-oss-120b-1:0".into(),
        };
        let options = ChatOptions {
            max_completion_tokens: Some(128),
            reasoning_effort: Some("low".into()),
            ..Default::default()
        };
        let messages = [ChatMessage::text("user", "Hello")];
        let req = OpenAiCompatProvider::new(ProviderId::Bedrock).build_chat_request(
            &ProviderRequestContext {
                model_ref: &model_ref,
                credentials: &creds,
                messages: &messages,
                tools: None,
                chat_tools: None,
                chat_tools_raw: None,
                stream: false,
                options: &options,
            },
        );
        assert_eq!(
            req.url,
            "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1/chat/completions"
        );
        assert!(
            req.headers
                .iter()
                .any(|(k, v)| k == "Authorization" && v == "Bearer bedrock-test")
        );
        assert_eq!(
            req.body
                .get("max_completion_tokens")
                .and_then(|v| v.as_u64()),
            Some(128)
        );
        assert_eq!(
            req.body.get("reasoning_effort").and_then(|v| v.as_str()),
            Some("low")
        );
        assert_eq!(
            req.body.get("model").and_then(|v| v.as_str()),
            Some("openai.gpt-oss-120b-1:0")
        );

        let body = json!({"model": "bedrock:openai.gpt-oss-120b-1:0", "input": "hi"});
        let responses = OpenAiCompatProvider::new(ProviderId::Bedrock).build_responses_request(
            &ProviderResponsesContext {
                model_ref: &model_ref,
                credentials: &creds,
                body: &body,
                messages: &messages,
                tools: None,
                stream: false,
                options: &options,
            },
        );
        assert_eq!(
            responses.url,
            "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1/responses"
        );
        assert_eq!(
            responses.body.get("model").and_then(|v| v.as_str()),
            Some("openai.gpt-oss-120b-1:0")
        );
    }

    fn openai_chat_ctx<'a>(
        creds: &'a ProviderCredentials,
        model_ref: &'a ModelRef,
        messages: &'a [ChatMessage],
        options: &'a ChatOptions,
    ) -> ProviderRequestContext<'a> {
        ProviderRequestContext {
            model_ref,
            credentials: creds,
            messages,
            tools: None,
            chat_tools: None,
            chat_tools_raw: None,
            stream: false,
            options,
        }
    }

    #[test]
    fn gpt5_chat_request_omits_temperature() {
        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::OpenAi, "sk-test");
        let model_ref = ModelRef {
            provider: ProviderId::OpenAi,
            capability: None,
            model: "gpt-5.6-luna".into(),
            raw: "openai:gpt-5.6-luna".into(),
        };
        let options = ChatOptions {
            temperature: Some(0.0),
            top_p: Some(0.9),
            presence_penalty: Some(0.1),
            frequency_penalty: Some(0.1),
            ..Default::default()
        };
        let messages = [ChatMessage::text("user", "hi")];
        let req = OpenAiCompatProvider::new(ProviderId::OpenAi)
            .build_chat_request(&openai_chat_ctx(&creds, &model_ref, &messages, &options));
        assert!(req.body.get("temperature").is_none());
        assert!(req.body.get("top_p").is_none());
        assert!(req.body.get("presence_penalty").is_none());
        assert!(req.body.get("frequency_penalty").is_none());
    }

    #[test]
    fn gpt4o_chat_request_keeps_temperature() {
        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::OpenAi, "sk-test");
        let model_ref = ModelRef {
            provider: ProviderId::OpenAi,
            capability: None,
            model: "gpt-4o".into(),
            raw: "openai:gpt-4o".into(),
        };
        let options = ChatOptions {
            temperature: Some(0.0),
            ..Default::default()
        };
        let messages = [ChatMessage::text("user", "hi")];
        let req = OpenAiCompatProvider::new(ProviderId::OpenAi)
            .build_chat_request(&openai_chat_ctx(&creds, &model_ref, &messages, &options));
        assert_eq!(
            req.body.get("temperature").and_then(|v| v.as_f64()),
            Some(0.0)
        );
    }

    #[test]
    fn chat_request_bytes_flattens_extra_json_without_duplicate_keys() {
        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::OpenAi, "sk-test");
        let model_ref = ModelRef {
            provider: ProviderId::OpenAi,
            capability: None,
            model: "gpt-4o".into(),
            raw: "openai:gpt-4o".into(),
        };
        let options = ChatOptions {
            temperature: Some(0.2),
            extra_json: Some(json!({"temperature": 0.9, "custom_flag": true})),
            ..Default::default()
        };
        let messages = [ChatMessage::text("user", "hi")];
        let req = OpenAiCompatProvider::new(ProviderId::OpenAi)
            .build_chat_request_bytes(&openai_chat_ctx(&creds, &model_ref, &messages, &options));
        let raw = std::str::from_utf8(&req.body).or_fail();
        assert_eq!(raw.matches("\"temperature\"").count(), 1);
        let parsed: Value = serde_json::from_slice(&req.body).or_fail();
        assert_eq!(parsed["temperature"].as_f64(), Some(0.9));
        assert_eq!(parsed["custom_flag"].as_bool(), Some(true));
    }

    #[test]
    fn responses_request_bytes_strips_disallowed_fields_and_flattens_extra_json() {
        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::Groq, "gsk-test");
        let model_ref = ModelRef {
            provider: ProviderId::Groq,
            capability: None,
            model: "llama-3.3-70b-versatile".into(),
            raw: "groq:llama-3.3-70b-versatile".into(),
        };
        let options = ChatOptions {
            extra_json: Some(json!({"store": true, "top_k": 40})),
            ..Default::default()
        };
        let input = crate::responses::ResponseInput::Text("hi".into());
        let messages = [ChatMessage::text("user", "hi")];
        let req = OpenAiCompatProvider::new(ProviderId::Groq).build_responses_request_bytes(
            &ProviderResponsesBytesContext {
                model_ref: &model_ref,
                credentials: &creds,
                body: ProviderResponsesBody::Structured(
                    crate::providers::adapter::ResponseRequestSpec {
                        input: &input,
                        instructions: Some("be concise"),
                        tools: None,
                        previous_response_id: Some("resp_1"),
                        tool_choice: None,
                        reasoning: None,
                        prompt_cache_key: Some("cache_1"),
                    },
                ),
                messages: &messages,
                tools: None,
                stream: true,
                options: &options,
            },
        );
        let parsed: Value = serde_json::from_slice(&req.body).or_fail();
        assert_eq!(parsed["model"].as_str(), Some("llama-3.3-70b-versatile"));
        assert_eq!(parsed["stream"].as_bool(), Some(true));
        assert_eq!(parsed["top_k"].as_u64(), Some(40));
        assert!(parsed.get("previous_response_id").is_none());
        assert!(parsed.get("store").is_none());
        assert!(parsed.get("prompt_cache_key").is_none());
    }

    #[test]
    fn build_chat_request_bytes_uses_cached_tools_raw_and_parses_response_bytes() {
        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::OpenAi, "sk-test");
        let model_ref = ModelRef {
            provider: ProviderId::OpenAi,
            capability: None,
            model: "gpt-4o".into(),
            raw: "openai:gpt-4o".into(),
        };
        let specs = vec![crate::tools::ToolSpec {
            name: "echo".into(),
            description: Some("echo text".into()),
            parameters_schema: json!({"type": "object"}),
            static_tool: false,
        }];
        let active = crate::tools::ActiveToolSet::new(specs, crate::tools::ToolMode::Standard);
        let options = ChatOptions::default();
        let messages = [ChatMessage::text("user", "hi")];
        let provider = OpenAiCompatProvider::new(ProviderId::OpenAi);

        let ctx_raw = ProviderRequestContext {
            model_ref: &model_ref,
            credentials: &creds,
            messages: &messages,
            tools: active.specs_for_llm(),
            chat_tools: active.chat_tools_for_llm(),
            chat_tools_raw: active.chat_tools_raw_for_llm(),
            stream: false,
            options: &options,
        };
        let ctx_slice = ProviderRequestContext {
            chat_tools_raw: None,
            ..ctx_raw
        };
        let req_raw: Value =
            serde_json::from_slice(&provider.build_chat_request_bytes(&ctx_raw).body).or_fail();
        let req_slice: Value =
            serde_json::from_slice(&provider.build_chat_request_bytes(&ctx_slice).body).or_fail();
        assert_eq!(req_raw, req_slice);

        let resp_bytes = br#"{"id":"c1","choices":[{"index":0,"message":{"role":"assistant","content":"hi","reasoning_content":"thought"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#;
        let val: Value = serde_json::from_slice(resp_bytes).or_fail();
        let a = provider.parse_chat_response(&val).or_fail();
        let b = provider.parse_chat_response_bytes(resp_bytes).or_fail();
        assert_eq!(a.content, b.content);
        assert_eq!(a.finish_reason, b.finish_reason);
        assert_eq!(a.provider_blocks, b.provider_blocks);
    }
}

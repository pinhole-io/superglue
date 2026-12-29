use super::meta::merge_extra_json;
use super::types::{
    ChatCompletionRequestRef, FilteredExtraMap, OpenAiChatResponseEnvelope,
    ResponseCreateRequestBytesRef, ToolsField,
};
use super::*;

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

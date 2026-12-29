use super::output::{extract_output_text, function_calls};
use super::types::{ResponseObject, ResponseUsage, ResponseUsageDetails, ResponsesStreamRound};
use super::*;

pub(super) fn begin_responses_llm<'a>(
    request_id: &'a str,
    model_ref: &'a crate::providers::ModelRef,
    messages: &'a [ChatMessage],
    tools: Option<&'a [ToolSpec]>,
    options: &'a ChatOptions,
) -> crate::telemetry::openinference::LlmSpan {
    let params = crate::telemetry::openinference::InvocationParams {
        temperature: options.temperature,
        top_p: options.top_p,
        max_completion_tokens: options.max_completion_tokens,
        reasoning_effort: options.reasoning_effort.as_deref(),
        seed: options.seed,
    };
    crate::telemetry::openinference::LlmSpan::begin_chat(
        &crate::telemetry::openinference::LlmStart {
            session_id: request_id,
            model_name: &model_ref.model,
            provider: model_ref.provider.as_str(),
            messages,
            tools,
            params: &params,
        },
    )
}

pub(super) fn finish_responses_llm(
    llm: &crate::telemetry::openinference::LlmSpan,
    model_ref: &crate::providers::ModelRef,
    content: &str,
    calls: &[(String, String, String)],
    usage: Option<&proto::Usage>,
) {
    #[cfg(feature = "otlp")]
    {
        let tool_calls = if calls.is_empty() {
            None
        } else {
            Some(
                calls
                    .iter()
                    .map(|(id, name, arguments)| ToolCall {
                        id: id.clone(),
                        kind: "function".to_string(),
                        function: FunctionCall {
                            name: name.clone(),
                            arguments: arguments.clone(),
                        },
                    })
                    .collect(),
            )
        };
        let output = ChatMessage {
            role: "assistant".to_string(),
            content: if content.is_empty() {
                None
            } else {
                Some(MessageContent::Text(content.to_string()))
            },
            tool_calls,
            tool_call_id: None,
            name: None,
            refusal: None,
            provider_blocks: None,
        };
        llm.finish(&crate::telemetry::openinference::LlmFinish {
            model_name: &model_ref.model,
            provider: model_ref.provider.as_str(),
            finish_reason: None,
            usage,
            output: &output,
        });
    }
    #[cfg(not(feature = "otlp"))]
    {
        let _ = (llm, model_ref, content, calls, usage);
    }
}

pub(super) fn finish_responses_round(
    llm: &crate::telemetry::openinference::LlmSpan,
    model_ref: &crate::providers::ModelRef,
    round_state: &ResponsesStreamRound,
) {
    #[cfg(feature = "otlp")]
    {
        let calls: Vec<(String, String, String)> = round_state
            .function_calls
            .iter()
            .map(|call| {
                (
                    call.call_id.clone(),
                    call.name.clone(),
                    call.arguments.clone(),
                )
            })
            .collect();
        finish_responses_llm(
            llm,
            model_ref,
            &round_state.content,
            &calls,
            round_state.usage.as_ref(),
        );
    }
    #[cfg(not(feature = "otlp"))]
    {
        let _ = (llm, model_ref, round_state);
    }
}

pub(super) fn usage_from_response(u: &ResponseUsage) -> proto::Usage {
    proto::Usage {
        prompt_tokens: u.input_tokens.unwrap_or(0),
        completion_tokens: u.output_tokens.unwrap_or(0),
        total_tokens: u.total_tokens.unwrap_or(0),
        cached_tokens: u
            .input_tokens_details
            .as_ref()
            .and_then(|d| d.cached_tokens)
            .filter(|&n| n > 0),
        reasoning_tokens: None,
        cost_usd: crate::costing::sanitize_billed_cost_usd(u.cost),
    }
}

pub(super) fn usage_from_response_json(u: &Value) -> proto::Usage {
    let cached = crate::usage::cached_tokens_from_usage_json(u);
    proto::Usage {
        prompt_tokens: u.get("input_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
        completion_tokens: u.get("output_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
        total_tokens: u.get("total_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
        cached_tokens: cached,
        reasoning_tokens: None,
        cost_usd: crate::costing::billed_cost_usd_from_usage_json(u),
    }
}

pub(super) fn initial_previous_response_id(options: &ChatOptions) -> Option<String> {
    options
        .extra_json
        .as_ref()
        .and_then(|extra| extra.get("previous_response_id"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

#[cfg(test)]
pub(super) fn shape_responses_body(body: &mut Value, provider: &dyn crate::providers::LlmProvider) {
    if let Some(obj) = body.as_object_mut() {
        if !provider.supports_previous_response_id() {
            obj.remove("previous_response_id");
            obj.remove("store");
        }
        if !provider.supports_prompt_cache_key() {
            obj.remove("prompt_cache_key");
        }
    }
}

pub(super) fn response_object_from_normalized(
    normalized: crate::providers::NormalizedResponse,
) -> Result<ResponseObject, ResponseError> {
    let output: Vec<ResponseOutputItem> = normalized
        .output
        .as_array()
        .map(|items| {
            items
                .iter()
                .filter_map(|item| serde_json::from_value(item.clone()).ok())
                .collect()
        })
        .unwrap_or_default();
    let usage = normalized.usage.map(|u| ResponseUsage {
        input_tokens: Some(u.prompt_tokens),
        output_tokens: Some(u.completion_tokens),
        total_tokens: Some(u.total_tokens),
        input_tokens_details: u.cached_tokens.map(|cached| ResponseUsageDetails {
            cached_tokens: Some(cached),
        }),
        cost: u.cost_usd,
    });
    Ok(ResponseObject {
        id: normalized.id,
        output,
        usage,
        provider_blocks: normalized.provider_blocks,
    })
}

pub(super) async fn provider_responses_post(
    call: ResponsesPostCall<'_>,
) -> Result<(ResponseObject, String), ResponseError> {
    let ResponsesPostCall {
        http,
        credentials,
        messages,
        tool_specs,
        body,
        options,
        request_id,
        round,
    } = call;
    use crate::chat::post_json_bytes_cancellable;
    use crate::fallback::{FallbackPolicy, effective_models};

    let models = effective_models(&options.model, options.model_fallback.as_ref());
    let default_policy = FallbackPolicy::default();
    let policy = options
        .model_fallback
        .as_ref()
        .map(|c| &c.policy)
        .unwrap_or(&default_policy);

    let mut last_err = None;
    for (i, model_str) in models.iter().enumerate() {
        if i > 0 {
            crate::fallback::emit_model_fallback(
                options.status_emitter.as_ref(),
                request_id,
                &models[i - 1],
                model_str,
                round,
            )
            .await;
        }

        let model_ref = crate::providers::parse_model_ref(model_str);
        credentials
            .key_for(model_ref.provider)
            .map_err(ChatError::Credentials)?;

        let provider = crate::chat::resolve_chat_provider(&model_ref, credentials)?;
        let body_copy = match &body {
            crate::providers::ProviderResponsesBody::Value(v) => {
                crate::providers::ProviderResponsesBody::Value(v)
            }
            crate::providers::ProviderResponsesBody::Structured(spec) => {
                crate::providers::ProviderResponsesBody::Structured(
                    crate::providers::ResponseRequestSpec {
                        input: spec.input,
                        instructions: spec.instructions,
                        tools: spec.tools,
                        previous_response_id: spec.previous_response_id,
                        tool_choice: spec.tool_choice,
                        reasoning: spec.reasoning,
                        prompt_cache_key: spec.prompt_cache_key,
                    },
                )
            }
        };
        let ctx = crate::providers::ProviderResponsesBytesContext {
            model_ref: &model_ref,
            credentials,
            body: body_copy,
            messages,
            tools: tool_specs,
            stream: false,
            options,
        };
        let req = provider.build_responses_request_bytes(&ctx);

        let header_refs: Vec<(&str, &str)> = req
            .headers
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let llm = begin_responses_llm(request_id, &model_ref, messages, tool_specs, options);

        match post_json_bytes_cancellable(
            http,
            &req.url,
            req.body,
            &header_refs,
            Some(req.rate_limit_key),
            options.cancel.as_ref(),
        )
        .await
        {
            Ok(val) => {
                let normalized = provider.parse_responses_response(&val).map_err(|e| {
                    llm.fail(&e.to_string());
                    ResponseError::Chat(ChatError::Http(crate::http::Error::InvalidJson(
                        e.to_string(),
                    )))
                })?;
                let resp = match response_object_from_normalized(normalized) {
                    Ok(resp) => resp,
                    Err(err) => {
                        llm.fail(&err.to_string());
                        return Err(err);
                    }
                };
                let text = extract_output_text(&resp.output).unwrap_or_default();
                let calls = function_calls(&resp.output);
                let usage = resp.usage.as_ref().map(usage_from_response);
                finish_responses_llm(&llm, &model_ref, &text, &calls, usage.as_ref());
                return Ok((resp, model_ref.raw));
            }
            Err(e) => {
                llm.fail(&e.to_string());
                if i + 1 < models.len()
                    && crate::fallback::chat_error_eligible_for_fallback(&e, policy)
                {
                    last_err = Some(e);
                    continue;
                }
                return Err(ResponseError::from(e));
            }
        }
    }
    Err(last_err
        .map(ResponseError::from)
        .unwrap_or(ResponseError::Chat(ChatError::Http(
            crate::http::Error::InvalidJson("model fallback exhausted".into()),
        ))))
}

pub(super) async fn post_response(
    call: ResponsesPostCall<'_>,
) -> Result<(ResponseObject, String), ResponseError> {
    provider_responses_post(call).await
}

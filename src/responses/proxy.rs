#[cfg(feature = "gateway")]
use super::output::{extract_output_text, function_calls};
#[cfg(feature = "gateway")]
use super::response_finish::{
    begin_responses_llm, finish_responses_llm, provider_responses_post,
    response_object_from_normalized, usage_from_response,
};
use super::*;

/// Handle a `request_tools` router round in Responses API loops.
pub(super) async fn handle_responses_router_round(
    call: ResponsesRouterRound<'_>,
) -> Option<Vec<ResponseInputItem>> {
    let ResponsesRouterRound {
        http,
        credentials,
        messages,
        active_set,
        tool_calls,
        provider_blocks,
        assistant_text,
        route_model,
        options,
        request_id,
        round,
        previous_response_id,
        tool_input,
    } = call;
    let fallback_query = messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .and_then(|m| m.content.as_ref())
        .map(MessageContent::text_for_summary)
        .unwrap_or_default();
    let query = router_query_from_calls(tool_calls).unwrap_or(fallback_query);
    let user_context = user_context_for_route(messages, &query);
    let matched = resolve_tool_route(
        http,
        credentials,
        &user_context,
        active_set.dynamic_specs(),
        route_model,
        options,
        request_id,
    )
    .await;
    let catalog = (active_set.mode() == ToolMode::Code).then(|| active_set.route_catalog(&matched));
    active_set.apply_route(matched);
    let matched_names: Vec<String> = if active_set.mode() == ToolMode::Code {
        active_set.code_allowlist().into_iter().collect()
    } else {
        active_set
            .specs_for_llm()
            .unwrap_or(&[])
            .iter()
            .filter(|s| !s.static_tool && s.name != ROUTER_TOOL_NAME)
            .map(|s| s.name.clone())
            .collect()
    };
    emit_safe(options.status_emitter.as_ref(), {
        let mut ev = ProcessEvent::new(ProcessEventKind::ToolRoute, request_id, route_model);
        ev.round = round;
        ev.metadata.insert("route_query".to_string(), query);
        ev.metadata
            .insert("matched_tools".to_string(), matched_names.join(","));
        ev
    })
    .await;

    if let Some(catalog) = catalog {
        let catalog_json = serde_json::to_string(&catalog).unwrap_or_else(|_| "{}".into());
        messages.push(ChatMessage {
            role: "assistant".to_string(),
            content: assistant_text.map(MessageContent::Text),
            tool_calls: Some(tool_calls.to_vec()),
            tool_call_id: None,
            name: None,
            refusal: None,
            provider_blocks,
        });
        let mut outputs = Vec::with_capacity(tool_calls.len());
        for tc in tool_calls {
            let output_str = if tc.function.name == ROUTER_TOOL_NAME {
                catalog_json.clone()
            } else {
                r#"{"ok":false,"error":"deferred until after request_tools"}"#.to_string()
            };
            outputs.push(ResponseInputItem::FunctionCallOutput {
                call_id: tc.id.clone(),
                output: output_str.clone(),
            });
            messages.push(ChatMessage {
                role: "tool".to_string(),
                content: Some(MessageContent::Text(output_str)),
                tool_calls: None,
                tool_call_id: Some(tc.id.clone()),
                name: Some(tc.function.name.clone()),
                refusal: None,
                provider_blocks: None,
            });
        }
        Some(outputs)
    } else {
        reset_chain_after_context_mutation(previous_response_id, tool_input);
        None
    }
}

/// Gateway-facing single-hop Responses proxy returning raw JSON bytes without intermediate `Value` DOM.
#[cfg(feature = "gateway")]
pub(crate) async fn proxy_responses_post_bytes(
    http: &HttpClient,
    credentials: &crate::providers::ProviderCredentials,
    messages: &[ChatMessage],
    body: &Value,
    options: &ChatOptions,
    request_id: &str,
) -> Result<(bytes::Bytes, crate::providers::ModelRef), ResponseError> {
    use crate::chat::post_json_bytes_raw_cancellable;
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
                1,
            )
            .await;
        }

        let model_ref = crate::providers::parse_model_ref(model_str);
        credentials
            .key_for(model_ref.provider)
            .map_err(|e| ResponseError::Chat(ChatError::Credentials(e)))?;

        let provider = crate::chat::resolve_chat_provider(&model_ref, credentials)?;
        let ctx = crate::providers::ProviderResponsesBytesContext {
            model_ref: &model_ref,
            credentials,
            body: crate::providers::ProviderResponsesBody::Value(body),
            messages,
            tools: None,
            stream: false,
            options,
        };
        let req = provider.build_responses_request_bytes(&ctx);
        let header_refs: Vec<(&str, &str)> = req
            .headers
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let llm = begin_responses_llm(request_id, &model_ref, messages, None, options);

        match post_json_bytes_raw_cancellable(
            http,
            &req.url,
            req.body,
            &header_refs,
            Some(req.rate_limit_key),
            options.cancel.as_ref(),
        )
        .await
        {
            Ok(bytes) => {
                if provider.provider_id() == crate::providers::ProviderId::Anthropic {
                    let val: Value = serde_json::from_slice(&bytes).map_err(|e| {
                        llm.fail(&e.to_string());
                        ResponseError::Serde(e)
                    })?;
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
                    let encoded = bytes::Bytes::from(
                        serde_json::to_vec(&resp).map_err(ResponseError::Serde)?,
                    );
                    return Ok((encoded, model_ref));
                }

                #[cfg(feature = "otlp")]
                if crate::telemetry::openinference::is_otlp_active()
                    && let Ok(val) = serde_json::from_slice::<Value>(&bytes)
                    && let Ok(normalized) = provider.parse_responses_response(&val)
                    && let Ok(resp) = response_object_from_normalized(normalized)
                {
                    let text = extract_output_text(&resp.output).unwrap_or_default();
                    let calls = function_calls(&resp.output);
                    let usage = resp.usage.as_ref().map(usage_from_response);
                    finish_responses_llm(&llm, &model_ref, &text, &calls, usage.as_ref());
                }
                #[cfg(not(feature = "otlp"))]
                let _ = &llm;

                return Ok((bytes, model_ref));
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

/// Gateway-facing single-hop Responses proxy (non-streaming).
#[cfg(feature = "gateway")]
pub async fn proxy_responses_post(
    http: &HttpClient,
    credentials: &crate::providers::ProviderCredentials,
    messages: &[ChatMessage],
    body: &Value,
    options: &ChatOptions,
    request_id: &str,
) -> Result<(Value, crate::providers::ModelRef), ResponseError> {
    let (resp, model_used) = provider_responses_post(ResponsesPostCall {
        http,
        credentials,
        messages,
        tool_specs: None,
        body: crate::providers::ProviderResponsesBody::Value(body),
        options,
        request_id,
        round: 1,
    })
    .await?;
    let val = serde_json::to_value(&resp).map_err(ResponseError::Serde)?;
    let model_ref = crate::providers::parse_model_ref(&model_used);
    Ok((val, model_ref))
}

/// Gateway-facing single-hop Responses proxy (streaming).
#[cfg(feature = "gateway")]
pub async fn proxy_responses_stream(
    http: &HttpClient,
    credentials: &crate::providers::ProviderCredentials,
    messages: &[ChatMessage],
    body: &Value,
    options: &ChatOptions,
    _request_id: &str,
) -> Result<
    (
        impl futures_util::Stream<Item = Result<bytes::Bytes, crate::http::Error>> + Send + use<>,
        crate::providers::ModelRef,
    ),
    ResponseError,
> {
    let model_ref = crate::providers::parse_model_ref(&options.model);
    credentials
        .key_for(model_ref.provider)
        .map_err(|e| ResponseError::Chat(ChatError::Credentials(e)))?;

    let provider = crate::chat::resolve_chat_provider(&model_ref, credentials)?;
    let ctx = crate::providers::ProviderResponsesBytesContext {
        model_ref: &model_ref,
        credentials,
        body: crate::providers::ProviderResponsesBody::Value(body),
        messages,
        tools: None,
        stream: true,
        options,
    };
    let req = provider.build_responses_request_bytes(&ctx);
    let header_refs: Vec<(&str, &str)> = req
        .headers
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let stream = http
        .post_json_bytes_stream_with_headers(
            &req.url,
            req.body,
            &header_refs,
            Some(req.rate_limit_key),
        )
        .await
        .map_err(ResponseError::Http)?;
    Ok((stream, model_ref))
}

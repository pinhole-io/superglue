use super::chat_preflight::{chat_error_to_gateway, tool_specs_from_request};
use super::proxy_forward::{forward_proxy_completion, forward_proxy_completion_stream};
use super::response::usage_from_chat_response_bytes;
use super::types::ProxyForward;
use super::*;

/// Non-streaming completion proxy.
pub async fn proxy_completion(
    state: &GatewayState,
    auth: &AuthContext,
    body: GatewayCompletionBody,
) -> GatewayResult<(bytes::Bytes, String)> {
    let http = state.http.as_ref();
    let credentials = &state.credentials;
    let db = &state.db;
    #[cfg(feature = "capture")]
    let capture = state.capture_sink();
    let request_id = Uuid::new_v4().to_string();
    let user_id = crate::gateway::auth::resolve_user_id(auth, body.user.as_deref())?;
    let mut body = body;
    let requested = body.completion.model.clone();
    #[cfg(feature = "capture")]
    let max_response_bytes = capture_max_bytes(&capture);
    #[cfg(feature = "capture")]
    let mut tap = CaptureTap::begin(CaptureTapContext {
        sink: capture,
        request_id: request_id.clone(),
        user_id: user_id.clone(),
        key_id: auth.key_id.clone(),
        api: CaptureApi::ChatCompletions,
        model_requested: requested.clone(),
        stream: false,
        max_response_bytes,
    });
    let prepared = match prepare_model_call(
        db,
        auth,
        &user_id,
        &requested,
        &request_id,
        message_prompt_chars(&body.completion.messages),
        body.completion.max_completion_tokens,
    )
    .await
    {
        Ok(prepared) => prepared,
        Err(err) => {
            #[cfg(feature = "capture")]
            tap.finish_err(err.to_string());
            return Err(err);
        }
    };
    body.completion.model = prepared.model.clone();
    if let Some(effort) = prepared.reasoning_effort.clone() {
        body.completion.reasoning_effort = Some(effort);
    }
    let mut hold = prepared.hold;
    if proxy_provider::is_proxy_model(&body.completion.model) {
        let model = body.completion.model.clone();
        let target = match load_proxy(state, &model).await {
            Ok(target) => target,
            Err(err) => {
                hold.release().await;
                #[cfg(feature = "capture")]
                tap.finish_err(err.to_string());
                return Err(err);
            }
        };
        return forward_proxy_completion(ProxyForward {
            state,
            auth,
            body,
            target,
            request_id,
            user_id,
            hold,
            #[cfg(feature = "capture")]
            tap,
        })
        .await;
    }

    let mut options = chat_options_from_request(&body.completion, &request_id);
    apply_served_reasoning(
        &mut options,
        prepared.reasoning_effort.as_deref(),
        prepared.max_reasoning_effort.as_deref(),
        auth,
    );
    let tool_specs = tool_specs_from_request(&body.completion);
    let tool_refs = tool_specs.as_deref();
    #[cfg(feature = "capture")]
    if tap.is_active()
        && let Ok(request) = serde_json::to_value(&body.completion)
    {
        tap.set_request(&request);
    }

    let (bytes, model_ref) = match proxy_chat_post_bytes(
        http,
        credentials.as_ref(),
        &body.completion.messages,
        tool_refs,
        &options,
        &request_id,
    )
    .await
    {
        Ok(pair) => pair,
        Err(error) => {
            hold.release().await;
            #[cfg(feature = "capture")]
            tap.finish_err(error.to_string());
            return Err(chat_error_to_gateway(error));
        }
    };

    #[cfg(feature = "capture")]
    if tap.is_active() {
        tap.set_model_resolved(model_ref.raw.clone());
        if let Ok(val) = serde_json::from_slice::<Value>(&bytes) {
            tap.set_response(&val);
        }
    }

    if let Some(extracted) = usage_from_chat_response_bytes(&bytes) {
        let mut proto_usage = extracted.usage;
        let cost = resolve_proxy_cost(
            http,
            credentials,
            model_ref.provider,
            model_ref.raw.as_str(),
            &mut proto_usage,
            extracted.generation_id.as_deref(),
        )
        .await;
        if let Err(error) = record_usage_async(
            db,
            auth.key_id.as_deref(),
            &user_id,
            &model_ref.raw,
            &proto_usage,
            cost,
            &request_id,
        )
        .await
        {
            hold.release().await;
            return Err(error);
        }
        hold.disarm();
        #[cfg(feature = "capture")]
        tap.finish(Some(&proto_usage), Some(cost));
    } else {
        hold.release().await;
        #[cfg(feature = "capture")]
        tap.finish(None, None);
    }

    Ok((bytes, request_id))
}

/// Streaming completion proxy — forwards SSE bytes and logs usage after the stream ends.
pub async fn proxy_completion_stream(
    state: &GatewayState,
    auth: AuthContext,
    body: GatewayCompletionBody,
) -> GatewayResult<
    impl futures_util::Stream<Item = Result<bytes::Bytes, std::io::Error>> + Send + 'static,
> {
    let http = state.http.as_ref();
    let credentials = &state.credentials;
    let db = state.db.clone();
    #[cfg(feature = "capture")]
    let capture = state.capture_sink();
    let request_id = Uuid::new_v4().to_string();
    let user_id = crate::gateway::auth::resolve_user_id(&auth, body.user.as_deref())?;
    let mut body = body;
    let requested = body.completion.model.clone();
    #[cfg(feature = "capture")]
    let max_response_bytes = capture_max_bytes(&capture);
    #[cfg(feature = "capture")]
    let mut tap = CaptureTap::begin(CaptureTapContext {
        sink: capture,
        request_id: request_id.clone(),
        user_id: user_id.clone(),
        key_id: auth.key_id.clone(),
        api: CaptureApi::ChatCompletions,
        model_requested: requested.clone(),
        stream: true,
        max_response_bytes,
    });
    let prepared = match prepare_model_call(
        &db,
        &auth,
        &user_id,
        &requested,
        &request_id,
        message_prompt_chars(&body.completion.messages),
        body.completion.max_completion_tokens,
    )
    .await
    {
        Ok(prepared) => prepared,
        Err(err) => {
            #[cfg(feature = "capture")]
            tap.finish_err(err.to_string());
            return Err(err);
        }
    };
    body.completion.model = prepared.model.clone();
    if let Some(effort) = prepared.reasoning_effort.clone() {
        body.completion.reasoning_effort = Some(effort);
    }
    let model = prepared.model.clone();
    let hold = prepared.hold;
    if proxy_provider::is_proxy_model(&model) {
        let target = match load_proxy(state, &model).await {
            Ok(target) => target,
            Err(err) => {
                hold.release().await;
                #[cfg(feature = "capture")]
                tap.finish_err(err.to_string());
                return Err(err);
            }
        };
        return forward_proxy_completion_stream(ProxyForward {
            state,
            auth: &auth,
            body,
            target,
            request_id,
            user_id,
            hold,
            #[cfg(feature = "capture")]
            tap,
        })
        .await;
    }

    let mut options = chat_options_from_request(&body.completion, &request_id);
    apply_served_reasoning(
        &mut options,
        prepared.reasoning_effort.as_deref(),
        prepared.max_reasoning_effort.as_deref(),
        &auth,
    );
    let tool_specs = tool_specs_from_request(&body.completion);
    let tool_refs = tool_specs.as_deref();
    #[cfg(feature = "capture")]
    if tap.is_active()
        && let Ok(request) = serde_json::to_value(&body.completion)
    {
        tap.set_request(&request);
    }

    let (byte_stream, model_ref) = match proxy_chat_stream(
        http,
        credentials.as_ref(),
        &body.completion.messages,
        tool_refs,
        &options,
        &request_id,
    )
    .await
    {
        Ok(value) => value,
        Err(error) => {
            hold.release().await;
            #[cfg(feature = "capture")]
            tap.finish_err(error.to_string());
            return Err(chat_error_to_gateway(error));
        }
    };

    let is_anthropic = model_ref.provider == ProviderId::Anthropic;
    let key_id = auth.key_id.clone();
    let model_raw = model_ref.raw.clone();
    let provider = model_ref.provider;
    let http = http.clone();
    let credentials = Arc::clone(credentials);
    let (tx, rx) = mpsc::channel(GATEWAY_STREAM_BUFFER);

    tokio::spawn(async move {
        let mut tx = Some(tx);
        let mut hold = hold;
        let mut stream = byte_stream;
        let mut scanner = SseUsageFastScanner::default();
        let mut round_usage: Option<proto::Usage> = None;
        let mut generation_id: Option<String> = None;
        #[cfg(feature = "capture")]
        let capture_active = tap.is_active();
        #[cfg(not(feature = "capture"))]
        let capture_active = false;
        let fast_skip = !capture_active && !is_anthropic;
        #[cfg(feature = "capture")]
        tap.set_model_resolved(model_raw.clone());

        while let Some(chunk) = stream.next().await {
            match chunk {
                Ok(bytes) => {
                    scanner.push_chunk(&bytes, fast_skip, |event| {
                        let data = event.data.trim();
                        #[cfg(feature = "capture")]
                        tap.push_sse(data);
                        if data == "[DONE]" {
                            return Ok::<_, std::convert::Infallible>(
                                std::ops::ControlFlow::Continue(()),
                            );
                        }
                        if is_anthropic {
                            let _ = crate::providers::anthropic_stream::AnthropicStreamAccumulator::apply_usage_from_sse_data(
                                &mut round_usage,
                                data,
                            );
                        } else if let Some(extracted) = extract_openai_chat_usage(data) {
                            if extracted.generation_id.is_some() {
                                generation_id = extracted.generation_id;
                            }
                            round_usage = Some(extracted.usage);
                        }
                        Ok(std::ops::ControlFlow::Continue(()))
                    });
                    if let Some(sender) = tx.as_ref()
                        && sender.send(Ok(bytes)).await.is_err()
                    {
                        hold.release().await;
                        #[cfg(feature = "capture")]
                        tap.finish(None, None);
                        return;
                    }
                }
                Err(e) => {
                    hold.release().await;
                    #[cfg(feature = "capture")]
                    tap.finish_err(e.to_string());
                    if let Some(sender) = tx.take() {
                        let _ = sender.send(Err(std::io::Error::other(e.to_string()))).await;
                    }
                    return;
                }
            }
        }

        if let Some(mut usage) = round_usage {
            if provider.exposes_generation_cost()
                && generation_id.as_deref().is_some_and(|id| !id.is_empty())
            {
                tx.take();
            }
            let cost = resolve_proxy_cost(
                &http,
                credentials.as_ref(),
                provider,
                model_raw.as_str(),
                &mut usage,
                generation_id.as_deref(),
            )
            .await;
            let recorded = record_usage_async(
                &db,
                key_id.as_deref(),
                &user_id,
                &model_raw,
                &usage,
                cost,
                &request_id,
            )
            .await
            .is_ok();
            if recorded {
                hold.disarm();
            } else {
                hold.release().await;
            }
            tx.take();
            #[cfg(feature = "capture")]
            tap.finish(Some(&usage), Some(cost));
        } else {
            hold.release().await;
            tx.take();
            #[cfg(feature = "capture")]
            tap.finish(None, None);
        }
    });

    Ok(ReceiverStream::new(rx))
}

pub(super) async fn load_proxy(state: &GatewayState, model: &str) -> GatewayResult<ProxyTarget> {
    proxy_provider::load_proxy_target_cached(
        &state.proxy_cache,
        &state.db,
        state.config.master_key_exposed(),
        model,
    )
    .await
}

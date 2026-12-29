use super::completion::{
    apply_chat_completion_chunk_event, emit_llm_call_error, heartbeat_timeout, http_stream_fail,
};
use super::event::apply_responses_stream_event_sync;
use super::response_finish::{begin_responses_llm, finish_responses_round};
use super::response_message::{
    should_retry_responses_stalled_round, try_apply_fast_responses_delta,
};
use super::sse_format::resolve_sse_event_type;
use super::tool::merge_chat_tool_dispatch;
use super::types::{ResponsesStreamRound, StreamedFunctionCall};
use super::*;

pub(super) async fn stream_one_response_round<FO, FR>(
    call: ResponsesPostCall<'_>,
    stall_retries: u32,
    callbacks: &mut StreamCallbacks<FO, FR>,
) -> Result<StreamedRound, ResponseError>
where
    FO: FnMut(String) + Send,
    FR: FnMut(String) + Send,
{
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
    let on_delta = &mut callbacks.on_delta;
    let on_reasoning_delta = &mut callbacks.on_reasoning_delta;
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
        if let Err(e) = credentials.key_for(model_ref.provider) {
            return Err(ResponseError::Chat(ChatError::Credentials(e)));
        }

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
            stream: true,
            options,
        };
        let req = provider.build_responses_request_bytes(&ctx);
        let header_refs: Vec<(&str, &str)> = req
            .headers
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let llm = begin_responses_llm(request_id, &model_ref, messages, tool_specs, options);

        let stream = match http
            .post_json_bytes_stream_with_headers(
                &req.url,
                req.body,
                &header_refs,
                Some(req.rate_limit_key),
            )
            .await
        {
            Ok(stream) => stream,
            Err(e) => {
                let chat_err = ChatError::Http(e);
                if i + 1 < models.len()
                    && crate::fallback::chat_error_eligible_for_fallback(&chat_err, policy)
                {
                    emit_llm_call_error(
                        options.status_emitter.as_ref(),
                        request_id,
                        model_str,
                        round,
                    );
                    last_err = Some(ResponseError::Chat(chat_err));
                    continue;
                }
                emit_llm_call_error(
                    options.status_emitter.as_ref(),
                    request_id,
                    model_str,
                    round,
                );
                if should_retry_responses_stalled_round(
                    &chat_err,
                    stall_retries,
                    &ResponsesStreamRound::default(),
                ) {
                    return Ok(StreamedRound::StallBeforeFirstToken);
                }
                return Err(ResponseError::Chat(chat_err));
            }
        };

        let mut round_state = ResponsesStreamRound::default();
        let model_used = model_ref.raw.clone();

        if model_ref.provider == crate::providers::ProviderId::Anthropic
            && !credentials.uses_gateway()
        {
            let mut acc = crate::providers::anthropic_stream::AnthropicStreamAccumulator::new();
            let mut parser = SseParser::new();
            let mut progress = HeartbeatWatch::new(http.config.stream_idle_timeout);
            futures_util::pin_mut!(stream);
            while let Some(chunk) = stream.next().await {
                if let Some(token) = &options.cancel
                    && token.is_cancelled()
                {
                    return Err(ResponseError::Cancelled);
                }
                let bytes = match chunk {
                    Ok(bytes) => bytes,
                    Err(e) => return http_stream_fail(e, stall_retries, &round_state),
                };
                let sse_outcome = match parser.push_bytes_with(&bytes, |event| {
                    let data = event.data.trim();
                    if data.is_empty() {
                        return Ok::<_, std::convert::Infallible>(ControlFlow::Continue(()));
                    }
                    if let Ok(Some(delta)) = acc.apply_sse_data(data) {
                        match delta {
                            crate::providers::anthropic_stream::AnthropicStreamDelta::Text(t) => {
                                on_delta(t);
                            }
                            crate::providers::anthropic_stream::AnthropicStreamDelta::Thinking(
                                t,
                            ) => {
                                on_reasoning_delta(t);
                            }
                        }
                    }
                    if acc.is_terminal() {
                        round_state.terminal = true;
                        return Ok(ControlFlow::Break(()));
                    }
                    Ok(ControlFlow::Continue(()))
                }) {
                    Ok(outcome) => outcome,
                    Err(SseCallbackError::Parse(e)) => {
                        return http_stream_fail(e, stall_retries, &round_state);
                    }
                    Err(SseCallbackError::Callback(never)) => match never {},
                };
                match progress.observe_chunk(
                    &parser,
                    sse_outcome.saw_model_event,
                    round_state.terminal,
                ) {
                    HeartbeatAction::Ignore => continue,
                    HeartbeatAction::Finish => {
                        round_state.terminal = true;
                        break;
                    }
                    HeartbeatAction::Stall => {
                        return http_stream_fail(heartbeat_timeout(), stall_retries, &round_state);
                    }
                    HeartbeatAction::Model => {}
                }
                if round_state.terminal {
                    break;
                }
            }
            let (outcome, thinking) = acc.into_round_outcome_with_thinking();
            round_state.response_id = uuid::Uuid::new_v4().to_string();
            round_state.content = outcome.content;
            round_state.reasoning = thinking;
            round_state.usage = outcome.usage;
            round_state.provider_blocks = outcome.provider_blocks;
            for tc in outcome.tool_calls {
                round_state.function_calls.push(StreamedFunctionCall {
                    call_id: tc.id,
                    name: tc.function.name,
                    arguments: tc.function.arguments,
                });
            }
            finish_responses_round(&llm, &model_ref, &round_state);
            return Ok(StreamedRound::Complete(Box::new(round_state), model_used));
        }

        let mut parser = SseParser::new();
        let mut progress = HeartbeatWatch::new(http.config.stream_idle_timeout);
        let mut pending_reasoning: Vec<String> = Vec::new();

        futures_util::pin_mut!(stream);
        while let Some(chunk) = stream.next().await {
            if let Some(token) = &options.cancel
                && token.is_cancelled()
            {
                return Err(ResponseError::Cancelled);
            }
            let bytes = match chunk {
                Ok(bytes) => bytes,
                Err(e) => return http_stream_fail(e, stall_retries, &round_state),
            };
            let sse_outcome = match parser.push_bytes_with(&bytes, |event| {
                let data = event.data.trim();
                if data.is_empty() {
                    return Ok::<_, std::convert::Infallible>(ControlFlow::Continue(()));
                }
                if data == "[DONE]" {
                    round_state.terminal = true;
                    return Ok(ControlFlow::Break(()));
                }
                let event_name = event.event;
                let pending_ref = options
                    .status_emitter
                    .is_some()
                    .then_some(&mut pending_reasoning);
                if try_apply_fast_responses_delta(
                    event_name,
                    data,
                    &mut round_state,
                    on_delta,
                    on_reasoning_delta,
                    pending_ref,
                ) {
                    return Ok(ControlFlow::Continue(()));
                }

                let known_responses_event =
                    event_name.is_some_and(|e| e.starts_with("response.") || e == "error");
                let v: Value = serde_json::from_str(data).unwrap_or(Value::Null);
                if !known_responses_event
                    && v.get("type").is_none()
                    && (v.get("choices").is_some() || v.get("usage").is_some())
                    && let Ok(chunk) = serde_json::from_value::<ChatCompletionChunk>(v.clone())
                    && apply_chat_completion_chunk_event(
                        &chunk,
                        &mut round_state,
                        on_delta,
                        on_reasoning_delta,
                    )
                {
                    return Ok(ControlFlow::Continue(()));
                }
                let event_type = resolve_sse_event_type(event_name, &v);
                apply_responses_stream_event_sync(
                    &v,
                    &event_type,
                    &mut round_state,
                    on_delta,
                    on_reasoning_delta,
                    options
                        .status_emitter
                        .is_some()
                        .then_some(&mut pending_reasoning),
                );
                Ok(ControlFlow::Continue(()))
            }) {
                Ok(outcome) => outcome,
                Err(SseCallbackError::Parse(e)) => {
                    return http_stream_fail(e, stall_retries, &round_state);
                }
                Err(SseCallbackError::Callback(never)) => match never {},
            };

            if let Some(emitter) = options.status_emitter.as_ref()
                && !pending_reasoning.is_empty()
            {
                for delta in pending_reasoning.drain(..) {
                    let mut ev = ProcessEvent::new(
                        ProcessEventKind::ReasoningDelta,
                        request_id,
                        &model_used,
                    );
                    ev.round = round;
                    ev.metadata.insert("delta".to_string(), delta);
                    emit_safe(Some(emitter), ev).await;
                }
            }

            let saw_terminal = round_state.terminal || round_state.chat_finish_reason.is_some();
            match progress.observe_chunk(&parser, sse_outcome.saw_model_event, saw_terminal) {
                HeartbeatAction::Ignore => continue,
                HeartbeatAction::Finish => {
                    round_state.terminal = true;
                    break;
                }
                HeartbeatAction::Stall => {
                    return http_stream_fail(heartbeat_timeout(), stall_retries, &round_state);
                }
                HeartbeatAction::Model => {}
            }
            // The response is finished; do not wait for the provider to close the
            // body (that idle tail added seconds before the turn could complete).
            if round_state.terminal {
                break;
            }
        }

        if let Some(err) = round_state.stream_error.as_ref() {
            emit_llm_call_error(
                options.status_emitter.as_ref(),
                request_id,
                model_str,
                round,
            );
            let chat_err = ChatError::Api(err.clone());
            if should_retry_responses_stalled_round(&chat_err, stall_retries, &round_state) {
                return Ok(StreamedRound::StallBeforeFirstToken);
            }
            return Err(ResponseError::StreamFailed(err.clone()));
        }

        merge_chat_tool_dispatch(&mut round_state);
        if round_state.provider_blocks.is_none() {
            round_state.provider_blocks = round_state.reasoning_trace.to_provider_blocks();
        }

        finish_responses_round(&llm, &model_ref, &round_state);
        return Ok(StreamedRound::Complete(Box::new(round_state), model_used));
    }

    let err = last_err.unwrap_or(ResponseError::Chat(ChatError::Http(
        crate::http::Error::InvalidJson("model fallback exhausted".into()),
    )));
    if let ResponseError::Chat(ref chat_err) = err
        && should_retry_responses_stalled_round(
            chat_err,
            stall_retries,
            &ResponsesStreamRound::default(),
        )
    {
        return Ok(StreamedRound::StallBeforeFirstToken);
    }
    Err(err)
}

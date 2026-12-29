use super::types::EarlyStreamToolFut;
use super::*;

/// Stream a chat completion, calling `on_delta` for each content token as it arrives.
///
/// Unlike [`complete_with_tools`], this function does **not** execute tool calls.
/// Input guardrails run on the last user message before the stream starts; output
/// guardrails run on the fully-accumulated response after the stream ends (no retry —
/// same behaviour as gluellm's simple streaming path).
#[instrument(
    skip(http, hooks, guardrails, messages, options, on_delta),
    fields(model = %options.model)
)]
pub async fn stream_complete<F>(
    http: &HttpClient,
    hooks: &HookRegistry,
    guardrails: &GuardrailRegistry,
    messages: Vec<ChatMessage>,
    options: &ChatOptions,
    mut on_delta: F,
) -> Result<StreamOutcome, ChatError>
where
    F: FnMut(String) + Send,
{
    let start = Instant::now();
    let request_id = options
        .request_id
        .clone()
        .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
    tracing::info!(
        request_id = %request_id,
        model = %options.model,
        "stream_complete started"
    );
    crate::telemetry::openinference::tag_chain(&request_id);

    let mut full_messages: Vec<ChatMessage> = Vec::with_capacity(messages.len() + 1);
    let _injected_prefix = prepend_system_messages(options, &mut full_messages);
    full_messages.extend(messages);
    crate::telemetry::openinference::set_input_text(&last_user_text(&full_messages));

    // --- Input guardrails ---
    if !guardrails.input_is_empty().await {
        let last_user = full_messages
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .and_then(|m| m.content.as_ref())
            .and_then(|c| c.as_text().map(str::to_string))
            .unwrap_or_default();

        let (outcome, guard_name) = guardrails.run_input(&last_user).await;
        match outcome {
            GuardrailOutcome::Allow(transformed) => {
                if transformed != last_user
                    && let Some(msg) = full_messages.iter_mut().rev().find(|m| m.role == "user")
                {
                    msg.content = Some(MessageContent::Text(transformed));
                }
            }
            GuardrailOutcome::Block(reason) => {
                return Err(ChatError::Guardrail(GuardrailError::new(
                    GuardrailStage::Input,
                    guard_name,
                    reason,
                )));
            }
        }
    }

    // --- PreCompletion hook (observation only) ---
    if !hooks.is_empty_for(&HookStage::PreCompletion).await {
        let last_user = full_messages
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .and_then(|m| m.content.as_ref())
            .and_then(|c| c.as_text().map(str::to_string))
            .unwrap_or_default();
        hooks
            .run(
                HookStage::PreCompletion,
                HookContext::new(HookStage::PreCompletion, last_user),
            )
            .await?;
    }

    // Check cancellation before initiating the stream.
    if let Some(token) = &options.cancel
        && token.is_cancelled()
    {
        return Err(ChatError::Cancelled);
    }

    let credentials = credentials_for(options);
    let model_ref = crate::providers::parse_model_ref(&options.model);
    credentials
        .key_for(model_ref.provider)
        .map_err(ChatError::Credentials)?;
    let provider = resolve_chat_provider(&model_ref, &credentials)?;
    let turn_context = TurnContext::new(options, &full_messages);
    let request_messages = turn_context.apply(&full_messages);
    let ctx = crate::providers::ProviderRequestContext {
        model_ref: &model_ref,
        credentials: &credentials,
        messages: &request_messages,
        tools: None,
        chat_tools: None,
        chat_tools_raw: None,
        stream: true,
        options,
    };
    let provider_req = provider.build_chat_request_bytes(&ctx);
    let header_refs: Vec<(&str, &str)> = provider_req
        .headers
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();

    tracing::debug!(%provider_req.url, "stream_complete POST (SSE)");

    let params = oi_params(options);
    let llm = begin_llm(
        &request_id,
        &model_ref.model,
        model_ref.provider.as_str(),
        &request_messages,
        None,
        &params,
    );
    let mut byte_stream = match http
        .post_json_bytes_stream_with_headers(
            &provider_req.url,
            provider_req.body,
            &header_refs,
            Some(provider_req.rate_limit_key),
        )
        .await
    {
        Ok(stream) => stream,
        Err(err) => {
            llm.fail(&err.to_string());
            return Err(ChatError::Http(err));
        }
    };
    tracing::debug!("stream_complete connection established, reading SSE chunks");

    let mut parser = SseParser::new();
    let mut progress = HeartbeatWatch::new(http.config.stream_idle_timeout);
    let mut outcome = StreamOutcome {
        content: String::with_capacity(512),
        finish_reason: None,
        usage: None,
        request_id: request_id.clone(),
    };
    let mut byte_count = 0usize;
    let mut event_count = 0usize;
    let mut pending_reasoning: Vec<String> = Vec::new();
    let mut saw_done = false;

    while let Some(chunk) = byte_stream.next().await {
        // Check cancellation between chunks.
        if let Some(token) = &options.cancel
            && token.is_cancelled()
        {
            return Err(ChatError::Cancelled);
        }

        let bytes = chunk?;
        byte_count += bytes.len();
        if tracing::enabled!(tracing::Level::TRACE) {
            let preview = String::from_utf8_lossy(&bytes[..bytes.len().min(120)]);
            tracing::trace!(
                chunk_bytes = bytes.len(),
                preview = ?&*preview,
                "stream_complete raw chunk"
            );
        }

        let sse_outcome = parser
            .push_bytes_with(&bytes, |event| {
                event_count += 1;
                if event.event == Some("error") {
                    return Err(ChatError::Api(format!(
                        "stream error event: {}",
                        event.data.trim()
                    )));
                }
                let data = event.data.trim();
                tracing::trace!(
                    event_count,
                    data_preview = ?&data[..data.len().min(80)],
                    "stream_complete SSE event"
                );
                if data == "[DONE]" {
                    tracing::trace!("stream_complete received [DONE]");
                    saw_done = true;
                    return Ok(ControlFlow::Break(()));
                }
                if data.is_empty() {
                    return Ok(ControlFlow::Continue(()));
                }
                if let Some(fast) = try_parse_fast_chat_chunk(data) {
                    if let FastChatChunkResult::One(choice) = fast {
                        if let Some(fr) = choice.finish_reason {
                            tracing::trace!(finish_reason = %fr, "stream_complete finish_reason");
                            outcome.finish_reason = Some(fr.into_owned());
                        }
                        if options.status_emitter.is_some()
                            && let Some(delta) = choice.delta.reasoning_text()
                        {
                            pending_reasoning.push(delta.to_string());
                        }
                        if let Some(delta) = choice.delta.content
                            && !delta.is_empty()
                        {
                            tracing::trace!(delta_len = delta.len(), "stream_complete delta");
                            outcome.content.push_str(&delta);
                            on_delta(delta.into_owned());
                        }
                    }
                    return Ok(ControlFlow::Continue(()));
                }

                let chunk: ChatCompletionChunk = match serde_json::from_str(data) {
                    Ok(c) => c,
                    Err(e) => {
                        tracing::warn!(
                            error = %e,
                            data_preview = ?&data[..data.len().min(200)],
                            "stream_complete JSON parse error"
                        );
                        return Err(ChatError::Serde(e));
                    }
                };

                if let Some(u) = &chunk.usage {
                    outcome.usage = Some(crate::usage::usage_from_compat(u));
                }

                for choice in &chunk.choices {
                    if let Some(fr) = &choice.finish_reason {
                        tracing::trace!(finish_reason = %fr, "stream_complete finish_reason");
                        outcome.finish_reason = Some(fr.clone());
                    }
                    if let Some(delta) = &choice.delta.content
                        && !delta.is_empty()
                    {
                        tracing::trace!(delta_len = delta.len(), "stream_complete delta");
                        outcome.content.push_str(delta);
                        on_delta(delta.clone());
                    }
                    if options.status_emitter.is_some()
                        && let Some(delta) = choice.delta.reasoning_text()
                    {
                        pending_reasoning.push(delta);
                    }
                }
                Ok(ControlFlow::Continue(()))
            })
            .map_err(|err| match err {
                SseCallbackError::Parse(e) => {
                    ChatError::Http(HttpError::InvalidJson(e.to_string()))
                }
                SseCallbackError::Callback(e) => e,
            })?;

        if !pending_reasoning.is_empty() {
            for delta in pending_reasoning.drain(..) {
                emit_reasoning_delta(
                    options.status_emitter.as_ref(),
                    &outcome.request_id,
                    &options.model,
                    1,
                    &delta,
                )
                .await;
            }
        }

        match progress.observe_chunk(
            &parser,
            sse_outcome.saw_model_event,
            outcome.finish_reason.is_some(),
        ) {
            HeartbeatAction::Ignore => continue,
            HeartbeatAction::Finish => break,
            HeartbeatAction::Stall => return Err(heartbeat_stall()),
            HeartbeatAction::Model => {}
        }

        if saw_done {
            break;
        }
    }

    finish_llm_round(
        &llm,
        &model_ref,
        &outcome.content,
        &[],
        outcome.finish_reason.as_deref(),
        outcome.usage.as_ref(),
    );

    // --- Output guardrails (no retry for streaming) ---
    if !guardrails.output_is_empty().await {
        let (out_outcome, guard_name) = guardrails.run_output(&outcome.content).await;
        match out_outcome {
            GuardrailOutcome::Allow(transformed) => {
                outcome.content = transformed;
            }
            GuardrailOutcome::Block(reason) => {
                return Err(ChatError::Guardrail(GuardrailError::new(
                    GuardrailStage::Output,
                    guard_name,
                    reason,
                )));
            }
        }
    }

    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    metrics::histogram!(crate::telemetry::metrics::STREAM_DURATION_MS, "model" => options.model.clone()).record(elapsed_ms);

    tracing::info!(
        request_id = %outcome.request_id,
        model = %options.model,
        byte_count,
        event_count,
        content_chars = outcome.content.len(),
        elapsed_ms,
        "stream_complete finished"
    );
    crate::telemetry::openinference::set_output_text(&outcome.content);

    Ok(outcome)
}

pub(crate) fn push_early_stream_tool<'a>(
    tc: ToolCall,
    in_flight: &mut FuturesUnordered<EarlyStreamToolFut<'a>>,
    dispatched_ids: &mut BTreeMap<String, ()>,
    ctx: DispatchCtx<'a>,
) {
    if dispatched_ids.contains_key(&tc.id) {
        return;
    }
    dispatched_ids.insert(tc.id.clone(), ());
    let tool_id = tc.id.clone();
    in_flight.push(Box::pin(async move {
        let msg = dispatch_one(&tc, ctx).await?;
        Ok((tool_id, msg))
    }));
}

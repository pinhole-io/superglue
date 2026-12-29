use super::*;

/// Stream a Responses API tool loop and allow bounded messages at each safe round boundary.
pub async fn stream_complete_with_tools_at_boundary<FO, FR>(
    http: &HttpClient,
    registry: &ToolRegistry,
    hooks: &HookRegistry,
    guardrails: &GuardrailRegistry,
    caller_messages: Vec<ChatMessage>,
    options: &ChatOptions,
    handlers: StreamToolHandlers<FO, FR>,
) -> Result<StreamToolOutcome, ResponseError>
where
    FO: FnMut(String) + Send,
    FR: FnMut(String) + Send,
{
    let StreamToolHandlers {
        callbacks,
        round_boundary,
    } = handlers;
    let StreamCallbacks {
        mut on_delta,
        mut on_reasoning_delta,
    } = callbacks;
    let start = Instant::now();
    let request_id = options
        .request_id
        .clone()
        .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
    crate::telemetry::openinference::tag_chain(&request_id);

    let mut messages: Vec<ChatMessage> = Vec::with_capacity(caller_messages.len() + 1);
    let injected_prefix = prepend_system_messages(options, &mut messages);
    messages.extend(caller_messages);
    let mut turn_context = TurnContext::new(options, &messages);
    let chain_input = messages
        .iter()
        .rev()
        .find(|message| message.role == "user")
        .and_then(|message| message.content.as_ref())
        .map(MessageContent::text_for_summary)
        .unwrap_or_default();
    crate::telemetry::openinference::set_input_text(&chain_input);

    if !guardrails.input_is_empty().await {
        let last_user = messages
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .and_then(|m| m.content.as_ref())
            .map(MessageContent::text_for_summary)
            .filter(|t| !t.trim().is_empty())
            .unwrap_or_default();
        let (outcome, guard_name) = guardrails.run_input(&last_user).await;
        match outcome {
            GuardrailOutcome::Allow(transformed) => {
                if transformed != last_user
                    && let Some(msg) = messages.iter_mut().rev().find(|m| m.role == "user")
                    && matches!(msg.content, Some(MessageContent::Text(_)))
                {
                    msg.content = Some(MessageContent::Text(transformed));
                }
            }
            GuardrailOutcome::Block(reason) => {
                return Err(fail_response_partial(
                    ResponseError::Chat(ChatError::Guardrail(GuardrailError::new(
                        GuardrailStage::Input,
                        guard_name,
                        reason,
                    ))),
                    &messages,
                    injected_prefix,
                ));
            }
        }
    }

    let (mut all_specs, specs_rev) = registry.list_specs_with_revision().await;
    let mut active_set = ActiveToolSet::new(all_specs.clone(), options.tool_mode);
    active_set.registry_revision = Some(specs_rev);
    active_set.restore_routed_from_messages(&messages);
    let mut closing = false;
    let route_model = options
        .tool_route_model
        .as_deref()
        .unwrap_or(DEFAULT_TOOL_ROUTE_MODEL);

    let mut api_calls = 0u32;
    let mut last_prompt_tokens: Option<u32> = None;
    let mut previous_response_id = initial_previous_response_id(options);
    let mut tool_input: Option<Vec<ResponseInputItem>> = None;
    let mut stall_retries = 0u32;
    let loop_guard = new_tool_loop_guard();
    let mut last_prefix_hash = None;
    let credentials = credentials_for(options);

    let outcome = loop {
        if api_calls >= options.max_tool_rounds {
            if options.answer_after_tool_cap && !closing && api_calls > 0 {
                closing = true;
            } else {
                return Err(fail_response_partial(
                    ResponseError::MaxToolRounds(options.max_tool_rounds),
                    &messages,
                    injected_prefix,
                ));
            }
        }
        api_calls += 1;
        if let Some(logger) = &options.context_event_logger {
            logger.log(format!(
                "context responses_stream_round={} messages={} chars={}",
                api_calls,
                messages.len(),
                estimate_context_chars(&messages),
            ));
        }

        if !hooks.is_empty_for(&HookStage::PreCompletion).await {
            let last_user = messages
                .iter()
                .rev()
                .find(|m| m.role == "user")
                .and_then(|m| m.content.as_ref())
                .map(MessageContent::text_for_summary)
                .filter(|t| !t.trim().is_empty())
                .unwrap_or_default();
            hooks
                .run(
                    HookStage::PreCompletion,
                    observation_hook_ctx(
                        HookStage::PreCompletion,
                        last_user,
                        &request_id,
                        api_calls,
                        &options.model,
                    ),
                )
                .await
                .map_err(|e| {
                    fail_response_partial(
                        ResponseError::Chat(ChatError::Hook(e)),
                        &messages,
                        injected_prefix,
                    )
                })?;
        }

        let len_before_summary = messages.len();
        let mutated = maybe_summarize_messages(
            &mut messages,
            crate::chat::SummarizeMessagesCall {
                http,
                credentials: &credentials,
                config: &options.summarize_context,
                aaak_enabled: options.aaak_compression_enabled,
                aaak_model: options.aaak_compression_model.as_deref(),
                summarize_model: &options.model,
                options,
                request_id: &request_id,
                last_prompt_tokens,
            },
        )
        .await
        .map_err(|e| fail_response_partial(ResponseError::from(e), &messages, injected_prefix))?;
        if mutated {
            turn_context.rebase_after_summary(len_before_summary, &messages);
            reset_chain_after_context_mutation(&mut previous_response_id, &mut tool_input);
        }

        emit_safe(options.status_emitter.as_ref(), {
            let mut ev =
                ProcessEvent::new(ProcessEventKind::LlmCallStart, &request_id, &options.model);
            ev.round = api_calls;
            ev
        })
        .await;

        refresh_available_tools(registry, &mut all_specs, &mut active_set, options.tool_mode).await;
        let active_specs = if closing {
            None
        } else {
            active_set.specs_for_llm()
        };
        let tools_owned = active_specs.map(tools_from_registry);
        let request_messages = turn_context.apply(&messages);
        log_prefix_guard(options, active_specs, &mut last_prefix_hash);
        notify_llm_payload(options, api_calls, &request_id, &request_messages);

        if tool_input.is_some()
            && !previous_response_id
                .as_ref()
                .is_some_and(|id| !id.is_empty())
        {
            tracing::warn!(
                "responses: clearing tool_input; cannot chain without previous_response_id"
            );
            tool_input = None;
        }

        let provider = crate::chat::resolve_chat_provider(
            &crate::providers::parse_model_ref(&options.model),
            &credentials,
        )?;
        let input = response_input_for(
            provider.supports_previous_response_id(),
            &request_messages,
            &previous_response_id,
            &tool_input,
        );

        let instructions = response_instructions(options, &turn_context);
        let reasoning = reasoning_from_options(options);
        let cache_key = response_cache_key(options);
        let body = crate::providers::ProviderResponsesBody::Structured(
            crate::providers::ResponseRequestSpec {
                input: &input,
                instructions: instructions.as_deref(),
                tools: tools_owned.as_deref(),
                previous_response_id: previous_response_id.as_deref(),
                tool_choice: options.tool_choice.as_ref(),
                reasoning: reasoning.as_ref(),
                prompt_cache_key: cache_key.as_deref(),
            },
        );

        let (mut round_state, round_model) = match stream_one_response_round(
            ResponsesPostCall {
                http,
                credentials: &credentials,
                messages: &request_messages,
                tool_specs: active_specs,
                body,
                options,
                request_id: &request_id,
                round: api_calls,
            },
            stall_retries,
            &mut StreamCallbacks::new(&mut on_delta, &mut on_reasoning_delta),
        )
        .await
        {
            Ok(StreamedRound::Complete(state, model)) => (*state, model),
            Ok(StreamedRound::StallBeforeFirstToken) => {
                stall_retries += 1;
                api_calls = api_calls.saturating_sub(1);
                tracing::warn!(
                    request_id = %request_id,
                    model = %options.model,
                    attempt = stall_retries,
                    "LLM stream stalled before first token — retrying round"
                );
                sleep(Duration::from_millis(400)).await;
                continue;
            }
            Err(e) => {
                return Err(fail_response_partial(e, &messages, injected_prefix));
            }
        };
        let model_used = round_model;
        previous_response_id = if round_state.response_id.is_empty() {
            None
        } else {
            Some(round_state.response_id.clone())
        };

        // Prefer completed output when it has real `call_…` ids; streamed SSE can briefly
        // carry only the output item id (`fc_…`) before `call_id` is known.
        let calls = resolve_round_function_calls(&round_state);
        let tool_call_count = calls.len() as u32;
        let estimated_cost = round_state
            .usage
            .as_mut()
            .map(|u| apply_resolved_cost_usd(&model_used, u, u.cost_usd));

        emit_safe(options.status_emitter.as_ref(), {
            let mut ev = ProcessEvent::new(ProcessEventKind::LlmCallEnd, &request_id, &model_used);
            ev.round = api_calls;
            ev.tool_call_count = tool_call_count;
            ev.usage = round_state.usage;
            ev.estimated_cost_usd = estimated_cost;
            ev
        })
        .await;
        if let Some(tokens) = round_state
            .usage
            .as_ref()
            .map(|usage| usage.prompt_tokens)
            .filter(|tokens| *tokens > 0)
        {
            last_prompt_tokens = Some(tokens);
        }

        if !closing && !calls.is_empty() {
            let tool_calls: Vec<ToolCall> = calls
                .iter()
                .map(|call| ToolCall {
                    id: call.call_id.clone(),
                    kind: "function".to_string(),
                    function: FunctionCall {
                        name: call.name.clone(),
                        arguments: call.arguments.clone(),
                    },
                })
                .collect();

            if active_set.has_router() && is_router_call(&tool_calls) {
                let assistant_text =
                    (!round_state.content.is_empty()).then(|| round_state.content.clone());
                let outputs = handle_responses_router_round(ResponsesRouterRound {
                    http,
                    credentials: &credentials,
                    messages: &mut messages,
                    active_set: &mut active_set,
                    tool_calls: &tool_calls,
                    provider_blocks: round_state.provider_blocks.clone(),
                    assistant_text,
                    route_model,
                    options,
                    request_id: &request_id,
                    round: api_calls,
                    previous_response_id: &mut previous_response_id,
                    tool_input: &mut tool_input,
                })
                .await;
                if let Some(outputs) = outputs
                    && previous_response_id
                        .as_ref()
                        .is_some_and(|id| !id.is_empty())
                {
                    tool_input = Some(outputs);
                }
                continue;
            }

            messages.push(ChatMessage {
                role: "assistant".to_string(),
                content: if round_state.content.is_empty() {
                    None
                } else {
                    Some(MessageContent::Text(round_state.content.clone()))
                },
                tool_calls: Some(tool_calls.clone()),
                tool_call_id: None,
                name: None,
                refusal: None,
                provider_blocks: round_state.provider_blocks.clone(),
            });

            let code_allowlist = (active_set.mode() == ToolMode::Code && active_set.routed)
                .then(|| Arc::new(active_set.code_allowlist()));
            let ctx = DispatchCtx {
                hooks,
                registry,
                status_emitter: options.status_emitter.as_ref(),
                request_id: &request_id,
                round: api_calls,
                model: &model_used,
                emit_start: true,
                tool_result_max_chars: options.tool_result_max_chars,
                loop_guard: Some(&loop_guard),
                cancel: options.cancel.as_ref(),
                code_allowlist,
                code_limits: options.code_limits.clone(),
            };
            let results = futures_util::future::join_all(
                tool_calls.iter().map(|tc| dispatch_one(tc, ctx.clone())),
            )
            .await;

            let mut outputs = Vec::new();
            for (r, tc) in results.into_iter().zip(tool_calls.iter()) {
                let msg = r.map_err(|e| {
                    fail_response_partial(ResponseError::from(e), &messages, injected_prefix)
                })?;
                messages.push(msg.clone());
                let out_text = msg
                    .content
                    .as_ref()
                    .and_then(|c| c.as_text())
                    .unwrap_or("{}");
                outputs.push(ResponseInputItem::FunctionCallOutput {
                    call_id: tc.id.clone(),
                    output: out_text.to_string(),
                });
            }
            if tool_round_closes(&messages) {
                closing = true;
            }

            let mut chain_reset = false;
            if let Some(store) = &options.image_store {
                let store = store.lock().await;
                if crate::images::attach_vision_from_tool_results(&mut messages, &store) > 0 {
                    reset_chain_after_context_mutation(&mut previous_response_id, &mut tool_input);
                    chain_reset = true;
                }
            }

            if !chain_reset && options.condense_tool_messages {
                let len_before = messages.len();
                condense_tool_round(
                    &mut messages,
                    options.aaak_tool_condensing,
                    options.context_block_provider.as_ref(),
                    options.context_event_logger.as_ref(),
                );
                if messages.len() != len_before {
                    reset_chain_after_context_mutation(&mut previous_response_id, &mut tool_input);
                    chain_reset = true;
                }
            }
            if !chain_reset {
                if previous_response_id
                    .as_ref()
                    .is_some_and(|id| !id.is_empty())
                {
                    tool_input = Some(outputs);
                } else {
                    tracing::warn!(
                        "responses: missing response_id after tool round; next call uses full history"
                    );
                    tool_input = None;
                }
            }
            if let Some(boundary) = &round_boundary {
                let injected = boundary().await.map_err(|e| {
                    fail_response_partial(ResponseError::Chat(e), &messages, injected_prefix)
                })?;
                if !injected.is_empty() {
                    messages.extend(injected);
                    reset_chain_after_context_mutation(&mut previous_response_id, &mut tool_input);
                }
            }
            continue;
        }

        let mut final_content = round_state.content;
        let final_usage = round_state.usage;

        messages.push(ChatMessage {
            role: "assistant".to_string(),
            content: if final_content.is_empty() {
                None
            } else {
                Some(MessageContent::Text(final_content.clone()))
            },
            tool_calls: None,
            tool_call_id: None,
            name: None,
            refusal: None,
            provider_blocks: round_state.provider_blocks.clone(),
        });

        if !guardrails.output_is_empty().await {
            let (out_outcome, guard_name) = guardrails.run_output(&final_content).await;
            match out_outcome {
                GuardrailOutcome::Allow(transformed) => {
                    final_content = transformed;
                    if let Some(last) = messages.iter_mut().rev().find(|m| m.role == "assistant") {
                        last.content = Some(MessageContent::Text(final_content.clone()));
                    }
                }
                GuardrailOutcome::Block(reason) => {
                    return Err(fail_response_partial(
                        ResponseError::Chat(ChatError::Guardrail(GuardrailError::new(
                            GuardrailStage::Output,
                            guard_name,
                            reason,
                        ))),
                        &messages,
                        injected_prefix,
                    ));
                }
            }
        }

        break StreamToolOutcome {
            content: final_content,
            finish_reason: Some("stop".into()),
            usage: final_usage,
            request_id: request_id.clone(),
            rounds: api_calls,
            model_used,
            messages: into_conversation_messages_for_client(messages, injected_prefix, 0),
        };
    };

    tracing::info!(
        request_id = %outcome.request_id,
        model = %outcome.model_used,
        rounds = outcome.rounds,
        elapsed_ms = start.elapsed().as_secs_f64() * 1000.0,
        "responses stream_complete_with_tools finished"
    );
    crate::telemetry::openinference::set_output_text(&outcome.content);

    Ok(outcome)
}

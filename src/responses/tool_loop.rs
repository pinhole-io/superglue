use super::output::{extract_output_text, function_calls};
use super::response_finish::{post_response, usage_from_response};
use super::*;

pub(super) async fn responses_tool_loop(
    http: &HttpClient,
    registry: &ToolRegistry,
    hooks: &HookRegistry,
    guardrails: &GuardrailRegistry,
    mut messages: Vec<ChatMessage>,
    user_message: String,
    options: &ChatOptions,
) -> Result<ResponseOutcome, ResponseError> {
    let start = Instant::now();
    let request_id = options
        .request_id
        .clone()
        .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
    crate::telemetry::openinference::tag_chain(&request_id);
    crate::telemetry::openinference::set_input_text(&user_message);

    let credentials = credentials_for(options);

    // Input guardrails on user message
    if !guardrails.input_is_empty().await {
        let (outcome, guard_name) = guardrails.run_input(&user_message).await;
        match outcome {
            GuardrailOutcome::Allow(_) => {}
            GuardrailOutcome::Block(reason) => {
                return Err(ResponseError::Chat(ChatError::Guardrail(
                    GuardrailError::new(GuardrailStage::Input, guard_name, reason),
                )));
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
    let mut model_used;
    let mut previous_response_id = initial_previous_response_id(options);
    let mut tool_input: Option<Vec<ResponseInputItem>> = None;
    let loop_guard = new_tool_loop_guard();
    let injected_prefix = injected_system_prefix_count(options);
    let turn_context = TurnContext::new(options, &messages);
    let mut last_prefix_hash = None;
    crate::chat::transition::emit_start(
        options.transition_log.as_ref(),
        &request_id,
        &conversation_messages_for_client(&messages, injected_prefix, 0),
    )
    .await;

    let outcome = loop {
        if api_calls >= options.max_tool_rounds {
            if options.answer_after_tool_cap && !closing && api_calls > 0 {
                closing = true;
            } else {
                return Err(ResponseError::MaxToolRounds(options.max_tool_rounds));
            }
        }
        api_calls += 1;
        if let Some(logger) = &options.context_event_logger {
            logger.log(format!(
                "context responses_round={} user_chars={} tool_items={}",
                api_calls,
                user_message.chars().count(),
                tool_input.as_ref().map_or(0, Vec::len),
            ));
        }

        if !hooks.is_empty_for(&HookStage::PreCompletion).await {
            hooks
                .run(
                    HookStage::PreCompletion,
                    observation_hook_ctx(
                        HookStage::PreCompletion,
                        user_message.clone(),
                        &request_id,
                        api_calls,
                        &options.model,
                    ),
                )
                .await?;
        }

        if options.status_emitter.is_some() {
            emit_safe(options.status_emitter.as_ref(), {
                let mut ev =
                    ProcessEvent::new(ProcessEventKind::LlmCallStart, &request_id, &options.model);
                ev.round = api_calls;
                ev
            })
            .await;
        }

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

        let (resp, round_model) = post_response(ResponsesPostCall {
            http,
            credentials: &credentials,
            messages: &request_messages,
            tool_specs: active_specs,
            body,
            options,
            request_id: &request_id,
            round: api_calls,
        })
        .await?;

        model_used = round_model;
        previous_response_id = Some(resp.id.clone());

        let mut usage_proto = resp.usage.as_ref().map(usage_from_response);
        let estimated_cost = usage_proto
            .as_mut()
            .map(|u| apply_resolved_cost_usd(&model_used, u, u.cost_usd));

        let calls = function_calls(&resp.output);
        let tool_call_count = calls.len() as u32;
        emit_safe(options.status_emitter.as_ref(), {
            let mut ev = ProcessEvent::new(ProcessEventKind::LlmCallEnd, &request_id, &model_used);
            ev.round = api_calls;
            ev.tool_call_count = tool_call_count;
            ev.usage = usage_proto;
            ev.estimated_cost_usd = estimated_cost;
            ev
        })
        .await;

        if !closing && !calls.is_empty() {
            let tool_calls: Vec<ToolCall> = calls
                .iter()
                .map(|(call_id, name, args)| ToolCall {
                    id: call_id.clone(),
                    kind: "function".to_string(),
                    function: FunctionCall {
                        name: name.clone(),
                        arguments: args.clone(),
                    },
                })
                .collect();
            if active_set.has_router() && is_router_call(&tool_calls) {
                let round_start = messages.len();
                let outputs = handle_responses_router_round(ResponsesRouterRound {
                    http,
                    credentials: &credentials,
                    messages: &mut messages,
                    active_set: &mut active_set,
                    tool_calls: &tool_calls,
                    provider_blocks: resp.provider_blocks.clone(),
                    assistant_text: None,
                    route_model,
                    options,
                    request_id: &request_id,
                    round: api_calls,
                    previous_response_id: &mut previous_response_id,
                    tool_input: &mut tool_input,
                })
                .await;
                if let Some(outputs) = outputs {
                    crate::chat::transition::emit_messages(
                        options.transition_log.as_ref(),
                        &request_id,
                        &messages[round_start..],
                    )
                    .await;
                    if previous_response_id
                        .as_ref()
                        .is_some_and(|id| !id.is_empty())
                    {
                        tool_input = Some(outputs);
                    }
                }
                continue;
            }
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
            let round_start = messages.len();
            messages.push(ChatMessage {
                role: "assistant".to_string(),
                content: None,
                tool_calls: Some(tool_calls.clone()),
                tool_call_id: None,
                name: None,
                refusal: None,
                provider_blocks: resp.provider_blocks.clone(),
            });
            for (r, (call_id, _, _)) in results.into_iter().zip(calls.iter()) {
                let msg = r?;
                let out_text = msg
                    .content
                    .as_ref()
                    .and_then(|c| c.as_text())
                    .unwrap_or("{}");
                outputs.push(ResponseInputItem::FunctionCallOutput {
                    call_id: call_id.clone(),
                    output: out_text.to_string(),
                });
                messages.push(msg);
            }
            if tool_round_closes(&messages) {
                closing = true;
            }
            let mut vision_attached = false;
            if let Some(store) = &options.image_store {
                let store = store.lock().await;
                vision_attached =
                    crate::images::attach_vision_from_tool_results(&mut messages, &store) > 0;
            }
            crate::chat::transition::emit_messages(
                options.transition_log.as_ref(),
                &request_id,
                &messages[round_start..],
            )
            .await;
            if vision_attached {
                reset_chain_after_context_mutation(&mut previous_response_id, &mut tool_input);
                continue;
            }
            tool_input = Some(outputs);
            continue;
        }

        let content = extract_output_text(&resp.output);

        messages.push(ChatMessage {
            role: "assistant".to_string(),
            content: content.clone().map(MessageContent::Text),
            tool_calls: None,
            tool_call_id: None,
            name: None,
            refusal: None,
            provider_blocks: resp.provider_blocks.clone(),
        });

        if !guardrails.output_is_empty().await {
            let text = content.clone().unwrap_or_default();
            let (guard_out, guard_name) = guardrails.run_output(&text).await;
            match guard_out {
                GuardrailOutcome::Allow(transformed) => {
                    if let Some(last) = messages.iter_mut().rev().find(|m| m.role == "assistant") {
                        last.content = Some(MessageContent::Text(transformed.clone()));
                    }
                    break ResponseOutcome {
                        id: resp.id,
                        content: Some(transformed),
                        rounds: api_calls,
                        usage: usage_proto,
                        request_id: request_id.clone(),
                        model_used: model_used.clone(),
                        raw_output: resp.output,
                        messages: into_conversation_messages_for_client(
                            messages,
                            injected_prefix,
                            0,
                        ),
                    };
                }
                GuardrailOutcome::Block(reason) => {
                    return Err(ResponseError::Chat(ChatError::Guardrail(
                        GuardrailError::new(GuardrailStage::Output, guard_name, reason),
                    )));
                }
            }
        }

        break ResponseOutcome {
            id: resp.id,
            content,
            rounds: api_calls,
            usage: usage_proto,
            request_id: request_id.clone(),
            model_used: model_used.clone(),
            raw_output: resp.output,
            messages: into_conversation_messages_for_client(messages, injected_prefix, 0),
        };
    };

    tracing::info!(
        request_id = %outcome.request_id,
        model = %outcome.model_used,
        rounds = outcome.rounds,
        elapsed_ms = start.elapsed().as_secs_f64() * 1000.0,
        "responses complete_with_tools finished"
    );
    crate::telemetry::openinference::set_output_text(outcome.content.as_deref().unwrap_or(""));

    Ok(outcome)
}

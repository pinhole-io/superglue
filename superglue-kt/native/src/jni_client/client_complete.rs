use super::*;

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientRunAgent(
    mut env: JNIEnv,
    _cl: JClass,
    handle: jlong,
    spec_json: JString,
    user_message: JString,
    timeout_secs: i64,
    connect_timeout_secs: i64,
    request_id: JString,
) -> jstring {
    let state = match get_client(handle as u64) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e);
            return std::ptr::null_mut();
        }
    };
    let spec = match parse_agent_spec(&jstring_to_rust(&mut env, &spec_json).unwrap_or_default()) {
        Ok(s) => s,
        Err(err) => {
            jthrow(&mut env, &err);
            return std::ptr::null_mut();
        }
    };
    let user_message = jstring_to_rust(&mut env, &user_message).unwrap_or_default();
    let http = match effective_http(
        &state.http,
        opt_i64(timeout_secs),
        opt_i64(connect_timeout_secs),
    ) {
        Ok(h) => h,
        Err(e) => {
            jthrow(&mut env, &e);
            return std::ptr::null_mut();
        }
    };
    let reg = Arc::clone(&state.registry);
    let hooks = Arc::clone(&state.hooks);
    let gds = Arc::clone(&state.guardrails);
    let mut opts = state.options.clone();
    let rid = opt_request_id(&mut env, &request_id);
    opts.request_id = rid;
    if !spec.model.is_empty() {
        opts.model = spec.model.clone();
    }
    opts.max_tool_rounds = spec.max_tool_rounds;
    let engine = SgAgentEngine::new(spec)
        .with_hooks(hooks)
        .with_guardrails(gds);
    let outcome = match runtime().block_on(engine.run(&http, &reg, user_message, &opts)) {
        Ok(o) => o,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return std::ptr::null_mut();
        }
    };
    jstr_from_str(&mut env, &completion_outcome_json(outcome))
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientComplete(
    mut env: JNIEnv,
    _cl: JClass,
    handle: jlong,
    user_message: JString,
    timeout_secs: i64,
    connect_timeout_secs: i64,
    request_id: JString,
    reasoning_effort: JString,
) -> jstring {
    let state = match get_client(handle as u64) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e);
            return std::ptr::null_mut();
        }
    };
    let user_message = jstring_to_rust(&mut env, &user_message).unwrap_or_default();
    let http = match effective_http(
        &state.http,
        opt_i64(timeout_secs),
        opt_i64(connect_timeout_secs),
    ) {
        Ok(h) => h,
        Err(e) => {
            jthrow(&mut env, &e);
            return std::ptr::null_mut();
        }
    };
    let messages = vec![ChatMessage::text("user", user_message)];
    let reg = Arc::clone(&state.registry);
    let hooks = Arc::clone(&state.hooks);
    let gds = Arc::clone(&state.guardrails);
    let options = finalize_call_options(
        &state.options,
        opt_request_id(&mut env, &request_id),
        opt_reasoning_effort(&mut env, &reasoning_effort),
    );
    let mut cancel_rx = state.cancel_tx.subscribe();
    let cancel_generation = *cancel_rx.borrow();
    let outcome = match runtime().block_on(async {
        tokio::select! {
            outcome = complete_with_tools(&http, &reg, &hooks, &gds, messages, &options) => {
                outcome.map_err(|e| e.to_string())
            }
            _ = wait_for_cancel(&mut cancel_rx, cancel_generation) => {
                Err("superglue execution cancelled".to_string())
            }
        }
    }) {
        Ok(o) => o,
        Err(e) => {
            jthrow(&mut env, &e);
            return std::ptr::null_mut();
        }
    };
    jstr_from_str(&mut env, &completion_outcome_json(outcome))
}

pub(super) async fn wait_for_cancel(rx: &mut tokio::sync::watch::Receiver<u64>, generation: u64) {
    loop {
        if *rx.borrow() != generation {
            return;
        }
        if rx.changed().await.is_err() {
            return;
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientCompleteMessages(
    mut env: JNIEnv,
    _cl: JClass,
    handle: jlong,
    messages_json: JString,
    timeout_secs: i64,
    connect_timeout_secs: i64,
    request_id: JString,
) -> jstring {
    let state = match get_client(handle as u64) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e);
            return std::ptr::null_mut();
        }
    };
    let mj = jstring_to_rust(&mut env, &messages_json).unwrap_or_default();
    let rust_messages: Vec<ChatMessage> = match serde_json::from_str(&mj) {
        Ok(m) => m,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return std::ptr::null_mut();
        }
    };
    let http = match effective_http(
        &state.http,
        opt_i64(timeout_secs),
        opt_i64(connect_timeout_secs),
    ) {
        Ok(h) => h,
        Err(e) => {
            jthrow(&mut env, &e);
            return std::ptr::null_mut();
        }
    };
    let reg = Arc::clone(&state.registry);
    let hooks = Arc::clone(&state.hooks);
    let gds = Arc::clone(&state.guardrails);
    let mut options = state.options.clone();
    options.request_id = opt_request_id(&mut env, &request_id);
    let outcome = match runtime().block_on(complete_with_tools(
        &http,
        &reg,
        &hooks,
        &gds,
        rust_messages,
        &options,
    )) {
        Ok(o) => o,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return std::ptr::null_mut();
        }
    };
    jstr_from_str(&mut env, &completion_outcome_json(outcome))
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientStream(
    mut env: JNIEnv,
    _cl: JClass,
    handle: jlong,
    user_message: JString,
    on_token: JObject,
    timeout_secs: i64,
    connect_timeout_secs: i64,
    request_id: JString,
) -> jstring {
    let jvm = ensure_jvm(&mut env);
    let state = match get_client(handle as u64) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e);
            return std::ptr::null_mut();
        }
    };
    let g_cb = match env.new_global_ref(&on_token) {
        Ok(g) => g,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return std::ptr::null_mut();
        }
    };
    let user_message = jstring_to_rust(&mut env, &user_message).unwrap_or_default();
    let http = match effective_http(
        &state.http,
        opt_i64(timeout_secs),
        opt_i64(connect_timeout_secs),
    ) {
        Ok(h) => h,
        Err(e) => {
            jthrow(&mut env, &e);
            return std::ptr::null_mut();
        }
    };
    let mut options = state.options.clone();
    options.request_id = opt_request_id(&mut env, &request_id);
    let messages = vec![ChatMessage::text("user", user_message)];
    let hooks = Arc::clone(&state.hooks);
    let guardrails = Arc::clone(&state.guardrails);
    let registry = Arc::clone(&state.registry);
    let has_tools = !runtime().block_on(registry.is_empty());
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    let jvm2 = jvm.clone();
    let g2 = g_cb.clone();
    let consumer = spawn_token_stream(jvm2, g2, rx);
    let on_delta = move |delta: String| {
        let _ = tx.send(delta);
    };
    let stream_result = if has_tools {
        runtime()
            .block_on(stream_complete_with_tools(
                &http,
                &registry,
                &hooks,
                &guardrails,
                messages,
                &options,
                StreamCallbacks::new(on_delta, |_| {}),
            ))
            .map(|o| superglue::chat::StreamOutcome {
                content: o.content,
                finish_reason: o.finish_reason,
                usage: o.usage,
                request_id: o.request_id,
            })
    } else {
        runtime().block_on(stream_complete(
            &http,
            &hooks,
            &guardrails,
            messages,
            &options,
            on_delta,
        ))
    };
    consumer.join();
    let outcome = match stream_result {
        Ok(o) => o,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return std::ptr::null_mut();
        }
    };
    jstr_from_str(&mut env, &stream_outcome_json(outcome))
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientBatch(
    mut env: JNIEnv,
    _cl: JClass,
    handle: jlong,
    requests_json: JString,
    max_concurrent: i32,
    error_strategy: JString,
    timeout_secs: i64,
    connect_timeout_secs: i64,
) -> jstring {
    let state = match get_client(handle as u64) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e);
            return std::ptr::null_mut();
        }
    };
    let rj = jstring_to_rust(&mut env, &requests_json).unwrap_or_default();
    let batch_requests: Vec<BatchRequest> =
        match serde_json::from_str::<Vec<serde_json::Value>>(&rj) {
            Ok(vs) => {
                let mut out = vec![];
                for v in vs {
                    let id = v.get("id").and_then(|x| x.as_str()).map(String::from);
                    let sp = v
                        .get("systemPrompt")
                        .and_then(|x| x.as_str())
                        .map(String::from);
                    let prompt = v
                        .get("prompt")
                        .and_then(|x| x.as_str())
                        .unwrap_or("")
                        .to_string();
                    let mut br = BatchRequest::new(prompt);
                    br.id = id;
                    br.system_prompt = sp;
                    out.push(br);
                }
                out
            }
            Err(e) => {
                jthrow(&mut env, &format!("batch requests: {e}"));
                return std::ptr::null_mut();
            }
        };
    let strategy = match jstring_to_rust(&mut env, &error_strategy)
        .unwrap_or_else(|_| "continue".to_string())
        .parse::<ErrorStrategy>()
    {
        Ok(s) => s,
        Err(_) => {
            jthrow(
                &mut env,
                "invalid error_strategy: expected 'continue', 'skip', or 'fail_fast'",
            );
            return std::ptr::null_mut();
        }
    };
    let config = BatchConfig {
        max_concurrent: (if max_concurrent < 0 {
            5
        } else {
            max_concurrent
        }) as usize,
        error_strategy: strategy,
        timeout: opt_i64(timeout_secs).map(|s| std::time::Duration::from_secs(s.max(0) as u64)),
        connect_timeout: opt_i64(connect_timeout_secs)
            .map(|s| std::time::Duration::from_secs(s.max(0) as u64)),
        cancel: None,
    };
    let http = Arc::clone(&state.http);
    let reg = Arc::clone(&state.registry);
    let hooks = Arc::clone(&state.hooks);
    let gds = Arc::clone(&state.guardrails);
    let options = state.options.clone();
    let response = match runtime().block_on(batch_complete(
        http,
        reg,
        hooks,
        gds,
        batch_requests,
        &options,
        config,
    )) {
        Ok(r) => r,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return std::ptr::null_mut();
        }
    };
    let results: Vec<_> = response
        .results
        .into_iter()
        .map(|r| {
            let usage = r.usage.as_ref().map(superglue::usage_to_json);
            json!({
                "id": r.id,
                "success": r.success,
                "content": r.content,
                "error": r.error,
                "rounds": r.rounds,
                "usage": usage,
                "elapsedSecs": r.elapsed_secs,
            })
        })
        .collect();
    let total_usage = response.total_usage.as_ref().map(superglue::usage_to_json);
    let v = json!({
        "results": results,
        "totalRequests": response.total_requests,
        "successful": response.successful,
        "failed": response.failed,
        "elapsedSecs": response.elapsed_secs,
        "totalUsage": total_usage,
    });
    jstr_from_str(&mut env, &v.to_string())
}

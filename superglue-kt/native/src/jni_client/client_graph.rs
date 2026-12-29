use super::client_complete::wait_for_cancel;
use super::*;

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientJudge(
    mut env: JNIEnv,
    _cl: JClass,
    handle: jlong,
    config_json: JString,
    state_json: JString,
    items_json: JString,
) -> jstring {
    let state = match get_client(handle as u64) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e);
            return std::ptr::null_mut();
        }
    };
    let config_raw = jstring_to_rust(&mut env, &config_json).unwrap_or_default();
    let state_raw = jstring_to_rust(&mut env, &state_json).unwrap_or_else(|_| "\"\"".to_string());
    let items_raw = jstring_to_rust(&mut env, &items_json).unwrap_or_else(|_| "[]".to_string());
    let config = match superglue::judge::JudgeConfig::from_json(&config_raw) {
        Ok(config) => config,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return std::ptr::null_mut();
        }
    };
    let judge_state: superglue::systemone::State = match serde_json::from_str(&state_raw) {
        Ok(value) => value,
        Err(_) => {
            jthrow(&mut env, "judge state is invalid");
            return std::ptr::null_mut();
        }
    };
    let items = if items_raw.trim().is_empty() {
        Vec::new()
    } else {
        match serde_json::from_str::<Vec<superglue::judge::JudgeItem>>(&items_raw) {
            Ok(items) => items,
            Err(_) => {
                jthrow(&mut env, "judge items are invalid");
                return std::ptr::null_mut();
            }
        }
    };
    let creds = superglue::chat::credentials_for(&state.options);
    let verdict = match runtime().block_on(superglue::judge::run(
        &state.http,
        &creds,
        &config,
        superglue::judge::JudgeInput {
            state: judge_state,
            items,
        },
        superglue::judge::JudgeOverrides::default(),
    )) {
        Ok(verdict) => verdict,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return std::ptr::null_mut();
        }
    };
    let encoded = match serde_json::to_string(&verdict) {
        Ok(encoded) => encoded,
        Err(_) => {
            jthrow(&mut env, "judge verdict is invalid");
            return std::ptr::null_mut();
        }
    };
    jstr_from_str(&mut env, &encoded)
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientRunGraph(
    mut env: JNIEnv,
    _cl: JClass,
    handle: jlong,
    spec_json: JString,
    input_json: JString,
) -> jstring {
    let state = match get_client(handle as u64) {
        Ok(state) => state,
        Err(err) => {
            jthrow(&mut env, &err);
            return std::ptr::null_mut();
        }
    };
    let spec_raw = jstring_to_rust(&mut env, &spec_json).unwrap_or_default();
    let input_raw = jstring_to_rust(&mut env, &input_json).unwrap_or_else(|_| "{}".to_string());
    let spec = match superglue::graph::GraphSpec::from_json(&spec_raw) {
        Ok(spec) => spec,
        Err(err) => {
            jthrow(&mut env, &err.to_string());
            return std::ptr::null_mut();
        }
    };
    let graph = match superglue::graph::Graph::from_spec(spec) {
        Ok(graph) => graph,
        Err(err) => {
            jthrow(&mut env, &err.to_string());
            return std::ptr::null_mut();
        }
    };
    let input: Value = match serde_json::from_str(&input_raw) {
        Ok(value) => value,
        Err(_) => {
            jthrow(&mut env, "graph input is invalid");
            return std::ptr::null_mut();
        }
    };
    let token = superglue::cancel::CancellationToken::new();
    let mut options = state.options.clone();
    options.cancel = Some(token.clone());
    let client = superglue::Client::from_parts(
        options,
        Arc::clone(&state.registry),
        Arc::clone(&state.hooks),
        Arc::clone(&state.guardrails),
        Arc::clone(&state.http),
    );
    let mut cancel_rx = state.cancel_tx.subscribe();
    let generation = *cancel_rx.borrow();
    let value = runtime().block_on(async {
        let token = token.clone();
        let watcher = tokio::spawn(async move {
            wait_for_cancel(&mut cancel_rx, generation).await;
            token.cancel();
        });
        let result = client.run_graph(&graph, input).await;
        watcher.abort();
        result
    });
    let value = match value {
        Ok(value) => value,
        Err(err) => {
            jthrow(&mut env, &err.to_string());
            return std::ptr::null_mut();
        }
    };
    let encoded = match serde_json::to_string(&value) {
        Ok(encoded) => encoded,
        Err(_) => {
            jthrow(&mut env, "graph output is invalid");
            return std::ptr::null_mut();
        }
    };
    jstr_from_str(&mut env, &encoded)
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientRunGraphTraced(
    mut env: JNIEnv,
    _cl: JClass,
    handle: jlong,
    spec_json: JString,
    input_json: JString,
) -> jstring {
    let state = match get_client(handle as u64) {
        Ok(state) => state,
        Err(err) => {
            jthrow(&mut env, &err);
            return std::ptr::null_mut();
        }
    };
    let spec_raw = jstring_to_rust(&mut env, &spec_json).unwrap_or_default();
    let input_raw = jstring_to_rust(&mut env, &input_json).unwrap_or_else(|_| "{}".to_string());
    let spec = match superglue::graph::GraphSpec::from_json(&spec_raw) {
        Ok(spec) => spec,
        Err(err) => {
            jthrow(&mut env, &err.to_string());
            return std::ptr::null_mut();
        }
    };
    let graph = match superglue::graph::Graph::from_spec(spec) {
        Ok(graph) => graph,
        Err(err) => {
            jthrow(&mut env, &err.to_string());
            return std::ptr::null_mut();
        }
    };
    let input: Value = match serde_json::from_str(&input_raw) {
        Ok(value) => value,
        Err(_) => {
            jthrow(&mut env, "graph input is invalid");
            return std::ptr::null_mut();
        }
    };
    let token = superglue::cancel::CancellationToken::new();
    let mut options = state.options.clone();
    options.cancel = Some(token.clone());
    let client = superglue::Client::from_parts(
        options,
        Arc::clone(&state.registry),
        Arc::clone(&state.hooks),
        Arc::clone(&state.guardrails),
        Arc::clone(&state.http),
    );
    let mut cancel_rx = state.cancel_tx.subscribe();
    let generation = *cancel_rx.borrow();
    let run = runtime().block_on(async {
        let token = token.clone();
        let watcher = tokio::spawn(async move {
            wait_for_cancel(&mut cancel_rx, generation).await;
            token.cancel();
        });
        let result = client.run_graph_traced(&graph, input).await;
        watcher.abort();
        result
    });
    let run = match run {
        Ok(run) => run,
        Err(err) => {
            jthrow(&mut env, &err.to_string());
            return std::ptr::null_mut();
        }
    };
    let encoded = json!({
        "value": run.value(),
        "mermaid": run.mermaid(),
    })
    .to_string();
    jstr_from_str(&mut env, &encoded)
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientTranscribe(
    mut env: JNIEnv,
    _cl: JClass,
    handle: jlong,
    filename: JString,
    audio: jni::objects::JByteArray,
    provider: JString,
) -> jstring {
    let state = match get_client(handle as u64) {
        Ok(state) => state,
        Err(err) => {
            jthrow(&mut env, &err);
            return std::ptr::null_mut();
        }
    };
    let filename = jstring_to_rust(&mut env, &filename).unwrap_or_default();
    let provider = jstring_to_rust(&mut env, &provider).unwrap_or_else(|_| "xai".to_string());
    let bytes = match env.convert_byte_array(&audio) {
        Ok(bytes) => bytes,
        Err(err) => {
            jthrow(&mut env, &err.to_string());
            return std::ptr::null_mut();
        }
    };
    let creds = superglue::providers::ProviderCredentials::from_env();
    let encoded = match runtime().block_on(superglue::audio::transcribe_json(
        &state.http,
        &creds,
        &provider,
        &filename,
        bytes,
    )) {
        Ok(encoded) => encoded,
        Err(err) => {
            jthrow(&mut env, &err.to_string());
            return std::ptr::null_mut();
        }
    };
    jstr_from_str(&mut env, &encoded)
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientCompleteObject(
    mut env: JNIEnv,
    _cl: JClass,
    handle: jlong,
    user_message: JString,
    schema_json: JString,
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
    let schema_raw = jstring_to_rust(&mut env, &schema_json).unwrap_or_default();
    let format: superglue::openai::JsonSchemaFormat = match serde_json::from_str(&schema_raw) {
        Ok(format) => format,
        Err(_) => {
            jthrow(&mut env, "object schema is invalid");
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
    let options = finalize_call_options(
        &state.options,
        opt_request_id(&mut env, &request_id),
        opt_reasoning_effort(&mut env, &reasoning_effort),
    );
    let object = match runtime().block_on(superglue::structured::complete_object(
        &http,
        &reg,
        &hooks,
        &gds,
        &user_message,
        &format,
        &options,
    )) {
        Ok(object) => object,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return std::ptr::null_mut();
        }
    };
    let encoded = match serde_json::to_string(&object.value) {
        Ok(encoded) => encoded,
        Err(_) => {
            jthrow(&mut env, "object value is invalid");
            return std::ptr::null_mut();
        }
    };
    jstr_from_str(&mut env, &encoded)
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientAddTypesafeGuardrail(
    mut env: JNIEnv,
    _cl: JClass,
    handle: jlong,
    policy_json: JString,
    stage: JString,
    name: JString,
) {
    let state = match get_client(handle as u64) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e);
            return;
        }
    };
    let stage_s = jstring_to_rust(&mut env, &stage).unwrap_or_else(|_| "both".to_string());
    let stages: Vec<GuardrailStage> = match stage_s.as_str() {
        "input" => vec![GuardrailStage::Input],
        "output" => vec![GuardrailStage::Output],
        "both" => vec![GuardrailStage::Input, GuardrailStage::Output],
        _ => {
            jthrow(
                &mut env,
                "invalid stage: expected 'input', 'output', or 'both'",
            );
            return;
        }
    };
    let policy_raw = jstring_to_rust(&mut env, &policy_json).unwrap_or_else(|_| "{}".to_string());
    let policy: superglue::systemone::TypeSafeGuardrailPolicy =
        match serde_json::from_str(&policy_raw) {
            Ok(policy) => policy,
            Err(e) => {
                jthrow(&mut env, &e.to_string());
                return;
            }
        };
    let name_s = jstring_to_rust(&mut env, &name).unwrap_or_else(|_| "typesafe".to_string());
    let creds = superglue::chat::credentials_for(&state.options);
    let handler: Arc<dyn GuardrailHandler> = Arc::new(
        superglue::systemone::TypeSafeGuardrail::new(Arc::clone(&state.http), creds, policy),
    );
    let gds = Arc::clone(&state.guardrails);
    runtime().block_on(async move {
        if stages.contains(&GuardrailStage::Input) {
            gds.add_input(GuardrailConfig {
                name: name_s.clone(),
                handler: Arc::clone(&handler),
            })
            .await;
        }
        if stages.contains(&GuardrailStage::Output) {
            gds.add_output(GuardrailConfig {
                name: name_s,
                handler,
            })
            .await;
        }
    });
}

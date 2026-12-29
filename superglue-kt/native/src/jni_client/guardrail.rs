use super::*;

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientRegisterGuardrail(
    mut env: JNIEnv,
    _cl: JClass,
    handle: jlong,
    callback: JObject,
    stage: JString,
    name: JString,
) {
    let jvm = ensure_jvm(&mut env);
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
                "invalid guardrail stage: expected 'input', 'output', or 'both'",
            );
            return;
        }
    };
    let name_s = jstring_to_rust(&mut env, &name).unwrap_or_else(|_| "guardrail".to_string());
    let name_f = if name_s.is_empty() {
        "guardrail".to_string()
    } else {
        name_s
    };
    let g = match env.new_global_ref(&callback) {
        Ok(g) => g,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return;
        }
    };
    let gds = Arc::clone(&state.guardrails);
    let name_c = name_f.clone();
    let jv = jvm;
    runtime().block_on(async move {
        for s in &stages {
            let filter = match s {
                GuardrailStage::Input => GuardrailStateFilter::Input,
                GuardrailStage::Output => GuardrailStateFilter::Output,
            };
            let kg = Arc::new(KotlinGuardrail {
                jvm: Arc::clone(&jv),
                callback: g.clone(),
                stage_filter: filter,
                name: name_c.clone(),
            }) as Arc<dyn GuardrailHandler>;
            let cfg = GuardrailConfig {
                name: name_c.clone(),
                handler: kg,
            };
            match s {
                GuardrailStage::Input => gds.add_input(cfg).await,
                GuardrailStage::Output => gds.add_output(cfg).await,
            }
        }
    });
}

// --- add_blocklist, add_max_length, add_pii, runAgent, complete, completeMessages, stream, batch

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientAddBlocklistGuardrail(
    mut env: JNIEnv,
    _cl: JClass,
    handle: jlong,
    patterns_json: JString,
    action: JString,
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
    let patterns: Vec<String> = match serde_json::from_str(
        &jstring_to_rust(&mut env, &patterns_json).unwrap_or_default(),
    ) {
        Ok(p) => p,
        Err(e) => {
            jthrow(&mut env, &format!("patterns json: {e}"));
            return;
        }
    };
    let bl_action = match jstring_to_rust(&mut env, &action)
        .unwrap_or_default()
        .as_str()
    {
        "" | "block" => BlocklistAction::Block,
        "redact" => BlocklistAction::Redact,
        o => {
            jthrow(
                &mut env,
                &format!("invalid blocklist action {o:?}; expected 'block' or 'redact'"),
            );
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
    let name_str = jstring_to_rust(&mut env, &name).unwrap_or_else(|_| "blocklist".to_string());
    let patterns_ref: Vec<&str> = patterns.iter().map(|s| s.as_str()).collect();
    let handler: Arc<dyn GuardrailHandler> = match BlocklistGuardrail::new(&patterns_ref, bl_action)
    {
        Ok(b) => Arc::new(b.for_stages(stages.clone())),
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return;
        }
    };
    let gds = Arc::clone(&state.guardrails);
    runtime().block_on(async move {
        if stages.contains(&GuardrailStage::Input) {
            gds.add_input(GuardrailConfig {
                name: name_str.clone(),
                handler: Arc::clone(&handler),
            })
            .await;
        }
        if stages.contains(&GuardrailStage::Output) {
            gds.add_output(GuardrailConfig {
                name: name_str,
                handler,
            })
            .await;
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientAddMaxLengthGuardrail(
    mut env: JNIEnv,
    _cl: JClass,
    handle: jlong,
    max_input: i32,
    max_output: i32,
    strategy: JString,
    name: JString,
) {
    let state = match get_client(handle as u64) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e);
            return;
        }
    };
    let len_strategy = match jstring_to_rust(&mut env, &strategy)
        .unwrap_or_default()
        .as_str()
    {
        "" | "block" => LengthStrategy::Block,
        "truncate" => LengthStrategy::Truncate,
        o => {
            jthrow(
                &mut env,
                &format!("invalid strategy {o:?}; expected 'block' or 'truncate'"),
            );
            return;
        }
    };
    let max_in = if max_input < 0 {
        None
    } else {
        Some(max_input as usize)
    };
    let max_out = if max_output < 0 {
        None
    } else {
        Some(max_output as usize)
    };
    let handler: Arc<dyn superglue::guardrails::GuardrailHandler> =
        Arc::new(MaxLengthGuardrail::new(max_in, max_out, len_strategy));
    let name_s = jstring_to_rust(&mut env, &name).unwrap_or_else(|_| "max_length".to_string());
    let gds = Arc::clone(&state.guardrails);
    runtime().block_on(async move {
        if max_in.is_some() {
            gds.add_input(GuardrailConfig {
                name: name_s.clone(),
                handler: Arc::clone(&handler),
            })
            .await;
        }
        if max_out.is_some() {
            gds.add_output(GuardrailConfig {
                name: name_s,
                handler,
            })
            .await;
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientAddPiiGuardrail(
    mut env: JNIEnv,
    _cl: JClass,
    handle: jlong,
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
    let name_s = jstring_to_rust(&mut env, &name).unwrap_or_else(|_| "pii_redact".to_string());
    let gds = Arc::clone(&state.guardrails);
    runtime().block_on(async move {
        if stages.contains(&GuardrailStage::Input) {
            gds.add_input(GuardrailConfig {
                name: name_s.clone(),
                handler: Arc::new(
                    PiiRedactGuardrail::new().for_stages(vec![GuardrailStage::Input]),
                ),
            })
            .await;
        }
        if stages.contains(&GuardrailStage::Output) {
            gds.add_output(GuardrailConfig {
                name: name_s,
                handler: Arc::new(
                    PiiRedactGuardrail::new().for_stages(vec![GuardrailStage::Output]),
                ),
            })
            .await;
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientSystemOne(
    mut env: JNIEnv,
    _cl: JClass,
    handle: jlong,
    state_json: JString,
    questions_json: JString,
    model: JString,
) -> jstring {
    let state = match get_client(handle as u64) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e);
            return std::ptr::null_mut();
        }
    };
    let state_raw = jstring_to_rust(&mut env, &state_json).unwrap_or_else(|_| "\"\"".to_string());
    let questions_raw =
        jstring_to_rust(&mut env, &questions_json).unwrap_or_else(|_| "{}".to_string());
    let model = opt_request_id(&mut env, &model);
    let state_value: Value = match serde_json::from_str(&state_raw) {
        Ok(v) => v,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return std::ptr::null_mut();
        }
    };
    let questions_value: Value = match serde_json::from_str(&questions_raw) {
        Ok(v) => v,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return std::ptr::null_mut();
        }
    };
    let request =
        match superglue::systemone::request_from_parts(state_value, questions_value, model) {
            Ok(request) => request,
            Err(e) => {
                jthrow(&mut env, &e.to_string());
                return std::ptr::null_mut();
            }
        };
    let creds = superglue::chat::credentials_for(&state.options);
    let response = match runtime().block_on(superglue::systemone::system_one(
        &state.http,
        &creds,
        request,
    )) {
        Ok(response) => response,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return std::ptr::null_mut();
        }
    };
    let encoded = match serde_json::to_string(&response) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return std::ptr::null_mut();
        }
    };
    jstr_from_str(&mut env, &encoded)
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientDecisions(
    mut env: JNIEnv,
    _cl: JClass,
    handle: jlong,
    input_json: JString,
    questions_json: JString,
    model: JString,
) -> jstring {
    let state = match get_client(handle as u64) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e);
            return std::ptr::null_mut();
        }
    };
    let input_raw = jstring_to_rust(&mut env, &input_json).unwrap_or_else(|_| "\"\"".to_string());
    let questions_raw =
        jstring_to_rust(&mut env, &questions_json).unwrap_or_else(|_| "[]".to_string());
    let model = opt_request_id(&mut env, &model);
    let input_value: Value = match serde_json::from_str(&input_raw) {
        Ok(v) => v,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return std::ptr::null_mut();
        }
    };
    let questions_value: Value = match serde_json::from_str(&questions_raw) {
        Ok(v) => v,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return std::ptr::null_mut();
        }
    };
    let request =
        match superglue::decisions::request_from_parts(input_value, questions_value, model) {
            Ok(request) => request,
            Err(e) => {
                jthrow(&mut env, &e.to_string());
                return std::ptr::null_mut();
            }
        };
    let creds = superglue::chat::credentials_for(&state.options);
    let response = match runtime().block_on(superglue::decisions::decisions(
        &state.http,
        &creds,
        request,
    )) {
        Ok(response) => response,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return std::ptr::null_mut();
        }
    };
    let encoded = match serde_json::to_string(&response) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return std::ptr::null_mut();
        }
    };
    jstr_from_str(&mut env, &encoded)
}

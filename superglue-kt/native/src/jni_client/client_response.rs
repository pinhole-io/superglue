use super::*;

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientCompleteResponse(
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
    let reg = Arc::clone(&state.registry);
    let hooks = Arc::clone(&state.hooks);
    let gds = Arc::clone(&state.guardrails);
    let options = finalize_call_options(
        &state.options,
        opt_request_id(&mut env, &request_id),
        opt_reasoning_effort(&mut env, &reasoning_effort),
    );
    let outcome = match runtime().block_on(complete_response_with_tools(
        &http,
        &reg,
        &hooks,
        &gds,
        user_message,
        &options,
    )) {
        Ok(o) => o,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return std::ptr::null_mut();
        }
    };
    jstr_from_str(&mut env, &response_outcome_json(outcome))
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientStreamResponse(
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
    let hooks = Arc::clone(&state.hooks);
    let guardrails = Arc::clone(&state.guardrails);
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    let jvm2 = jvm.clone();
    let g2 = g_cb.clone();
    let consumer = spawn_token_stream(jvm2, g2, rx);
    let on_delta = move |delta: String| {
        let _ = tx.send(delta);
    };
    let stream_result = runtime().block_on(stream_response_api(
        &http,
        &hooks,
        &guardrails,
        user_message,
        &options,
        on_delta,
    ));
    consumer.join();
    let outcome = match stream_result {
        Ok(o) => o,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return std::ptr::null_mut();
        }
    };
    jstr_from_str(&mut env, &response_stream_outcome_json(outcome))
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientConnectMcpStdio(
    mut env: JNIEnv,
    _cl: JClass,
    handle: jlong,
    command: JString,
    args_json: JString,
    env_json: JString,
    prefix: JString,
) {
    let state = match get_client(handle as u64) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e);
            return;
        }
    };
    let command = jstring_to_rust(&mut env, &command).unwrap_or_default();
    let args_raw = jstring_to_rust(&mut env, &args_json).unwrap_or_else(|_| "[]".to_string());
    let args: Vec<String> = serde_json::from_str(&args_raw).unwrap_or_default();
    let env_map: Option<std::collections::HashMap<String, String>> = {
        let raw = jstring_to_rust(&mut env, &env_json).unwrap_or_default();
        if raw.is_empty() {
            None
        } else {
            serde_json::from_str(&raw).ok()
        }
    };
    let prefix = opt_request_id(&mut env, &prefix);
    let reg = Arc::clone(&state.registry);
    let session = match runtime().block_on(McpSession::connect_stdio(McpStdioConfig {
        command,
        args,
        env: env_map,
        label: prefix.clone(),
    })) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return;
        }
    };
    if let Err(e) = runtime().block_on(session.register_tools(&reg, prefix.as_deref())) {
        jthrow(&mut env, &e.to_string());
        return;
    }
    state.mcp_sessions.lock().unwrap().push(session);
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientConnectMcpHttp(
    mut env: JNIEnv,
    _cl: JClass,
    handle: jlong,
    url: JString,
    prefix: JString,
) {
    let state = match get_client(handle as u64) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e);
            return;
        }
    };
    let url = jstring_to_rust(&mut env, &url).unwrap_or_default();
    let prefix = opt_request_id(&mut env, &prefix);
    let reg = Arc::clone(&state.registry);
    let session = match runtime().block_on(McpSession::connect_http(McpHttpConfig {
        url,
        label: prefix.clone(),
        auth_header: None,
        custom_headers: Default::default(),
    })) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return;
        }
    };
    if let Err(e) = runtime().block_on(session.register_tools(&reg, prefix.as_deref())) {
        jthrow(&mut env, &e.to_string());
        return;
    }
    state.mcp_sessions.lock().unwrap().push(session);
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientUploadFile(
    mut env: JNIEnv,
    _cl: JClass,
    handle: jlong,
    path: JString,
    purpose: JString,
    provider: JString,
) -> jstring {
    let state = match get_client(handle as u64) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e);
            return std::ptr::null_mut();
        }
    };
    let path = jstring_to_rust(&mut env, &path).unwrap_or_default();
    let purpose_str =
        jstring_to_rust(&mut env, &purpose).unwrap_or_else(|_| "user_data".to_string());
    let purpose = match purpose_str.as_str() {
        "assistants" => superglue::files::FilePurpose::Assistants,
        "user_data" => superglue::files::FilePurpose::UserData,
        "batch" => superglue::files::FilePurpose::Batch,
        other => {
            jthrow(&mut env, &format!("unknown file purpose: {other}"));
            return std::ptr::null_mut();
        }
    };
    let provider_opt = opt_request_id(&mut env, &provider);
    let provider_id = provider_opt
        .as_deref()
        .and_then(superglue::client::provider_id_from_str)
        .unwrap_or_else(|| superglue::providers::parse_model_ref(&state.options.model).provider);
    let creds = superglue::chat::credentials_for(&state.options);
    let uploaded = match runtime().block_on(superglue::files::upload_file(
        &state.http,
        &creds,
        provider_id,
        std::path::Path::new(&path),
        purpose,
        state.max_upload_bytes,
    )) {
        Ok(u) => u,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return std::ptr::null_mut();
        }
    };
    let json = json!({
        "provider": uploaded.provider.to_string(),
        "fileId": uploaded.file_id,
        "filename": uploaded.filename,
        "bytes": uploaded.bytes,
        "purpose": uploaded.purpose.as_openai_str(),
    });
    jstr_from_str(&mut env, &json.to_string())
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientMessageWithFileBytes(
    mut env: JNIEnv,
    _cl: JClass,
    filename: JString,
    file_bytes: jni::objects::JByteArray,
    text: JString,
) -> jstring {
    let filename = jstring_to_rust(&mut env, &filename).unwrap_or_default();
    let text_opt = opt_request_id(&mut env, &text);
    let bytes: Vec<u8> = match env.convert_byte_array(&file_bytes) {
        Ok(b) => b,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return std::ptr::null_mut();
        }
    };
    let msg = superglue::files::message_with_file_bytes(text_opt.as_deref(), &filename, &bytes);
    let json = match serde_json::to_string(&msg) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e.to_string());
            return std::ptr::null_mut();
        }
    };
    jstr_from_str(&mut env, &json)
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientToolsRegistryPtr(
    mut env: JNIEnv,
    _cl: JClass,
    handle: jlong,
) -> jlong {
    let state = match get_client(handle as u64) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e);
            return 0;
        }
    };
    Arc::as_ptr(&state.registry) as jlong
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_superglue_kt_SuperglueNativeJni_clientHooksRegistryPtr(
    mut env: JNIEnv,
    _cl: JClass,
    handle: jlong,
) -> jlong {
    let state = match get_client(handle as u64) {
        Ok(s) => s,
        Err(e) => {
            jthrow(&mut env, &e);
            return 0;
        }
    };
    Arc::as_ptr(&state.hooks) as jlong
}

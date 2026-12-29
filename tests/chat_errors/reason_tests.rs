use super::*;

// ---------------------------------------------------------------------------
// Tool handler error propagates
// ---------------------------------------------------------------------------

#[tokio::test]
async fn tool_handler_error_propagates() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(tool_call_response("error_tool", "{}")),
        )
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new();
    reg.register(Arc::new(ErrorTool)).await.or_fail();
    let err = complete_with_tools(
        &http,
        &reg,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "trigger error")],
        &default_opts(server.uri()),
    )
    .await
    .err_or_fail();
    assert!(
        matches!(
            err.root_cause(),
            ChatError::Tool(ToolInvokeError::HandlerFailed { .. })
        ),
        "got {err:?}"
    );
}

// ---------------------------------------------------------------------------
// Options forwarded into request body
// ---------------------------------------------------------------------------

#[tokio::test]
async fn temperature_forwarded_to_request() {
    use std::sync::Mutex;
    use wiremock::Request;

    let server = MockServer::start().await;
    let captured: Arc<Mutex<Option<Value>>> = Arc::new(Mutex::new(None));
    let cap = Arc::clone(&captured);

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |req: &Request| {
            let body: Value = serde_json::from_slice(&req.body).unwrap_or_default();
            *cap.lock().or_fail() = Some(body);
            ResponseTemplate::new(200).set_body_json(text_response("hi"))
        })
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new();
    let opts = ChatOptions {
        base_url: server.uri(),
        api_key: secrecy::SecretString::from("test".to_string()),
        model: "mock".into(),
        max_tool_rounds: 4,
        temperature: Some(0.42),
        max_completion_tokens: Some(100),
        seed: Some(99),
        ..Default::default()
    };
    complete_with_tools(
        &http,
        &reg,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "hi")],
        &opts,
    )
    .await
    .or_fail();

    let body = captured.lock().or_fail().take().or_fail();
    let temp = body["temperature"].as_f64().or_fail();
    assert!((temp - 0.42).abs() < 1e-3, "temperature={temp}");
    assert_eq!(body["max_completion_tokens"], 100);
    assert_eq!(body["seed"], 99);
}

#[tokio::test]
async fn no_tools_means_tools_field_absent() {
    use std::sync::Mutex;
    use wiremock::Request;

    let server = MockServer::start().await;
    let captured: Arc<Mutex<Option<Value>>> = Arc::new(Mutex::new(None));
    let cap = Arc::clone(&captured);

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |req: &Request| {
            let body: Value = serde_json::from_slice(&req.body).unwrap_or_default();
            *cap.lock().or_fail() = Some(body);
            ResponseTemplate::new(200).set_body_json(text_response("hi"))
        })
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new(); // empty
    complete_with_tools(
        &http,
        &reg,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "hi")],
        &default_opts(server.uri()),
    )
    .await
    .or_fail();

    let body = captured.lock().or_fail().take().or_fail();
    assert!(
        body.get("tools").is_none(),
        "tools should be absent when registry is empty"
    );
}

#[tokio::test]
async fn system_prompt_prepended_as_first_message() {
    use std::sync::Mutex;
    use wiremock::Request;

    let server = MockServer::start().await;
    let captured: Arc<Mutex<Option<Value>>> = Arc::new(Mutex::new(None));
    let cap = Arc::clone(&captured);

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |req: &Request| {
            let body: Value = serde_json::from_slice(&req.body).unwrap_or_default();
            *cap.lock().or_fail() = Some(body);
            ResponseTemplate::new(200).set_body_json(text_response("hi"))
        })
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new();
    let opts = ChatOptions {
        base_url: server.uri(),
        api_key: secrecy::SecretString::from("test".to_string()),
        model: "mock".into(),
        max_tool_rounds: 4,
        system_prompt: Some("Be concise.".into()),
        ..Default::default()
    };
    complete_with_tools(
        &http,
        &reg,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "hello")],
        &opts,
    )
    .await
    .or_fail();

    let body = captured.lock().or_fail().take().or_fail();
    let messages = body["messages"].as_array().or_fail();
    assert!(messages.len() >= 2);
    assert_eq!(messages[0]["role"], "system");
    assert_eq!(messages[0]["content"], "Be concise.");
    assert_eq!(messages[1]["role"], "user");
}

// ---------------------------------------------------------------------------
// Usage and finish_reason extraction
// ---------------------------------------------------------------------------

#[tokio::test]
async fn usage_and_finish_reason_extracted() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "chatcmpl-usage",
            "model": "mock",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "pong"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}
        })))
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new();
    let out = complete_with_tools(
        &http,
        &reg,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "ping")],
        &default_opts(server.uri()),
    )
    .await
    .or_fail();

    assert_eq!(out.finish_reason.as_deref(), Some("stop"));
    let u = out.usage.as_ref().or_fail();
    assert_eq!(u.prompt_tokens, 12);
    assert_eq!(u.completion_tokens, 3);
    assert_eq!(u.total_tokens, 15);
}

#[tokio::test]
async fn finish_reason_length_surfaced() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "chatcmpl-len",
            "model": "mock",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "truncated…"},
                "finish_reason": "length"
            }]
        })))
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new();
    let out = complete_with_tools(
        &http,
        &reg,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "long")],
        &default_opts(server.uri()),
    )
    .await
    .or_fail();
    assert_eq!(out.finish_reason.as_deref(), Some("length"));
}

// When a tool call is truncated (finish_reason=="length"), the streaming loop
// must NOT try to parse the incomplete JSON. Instead it returns a soft error
// to the model, which then recovers with a text reply.
#[tokio::test]
async fn finish_reason_length_with_tool_call_returns_truncation_error_to_model() {
    let server = MockServer::start().await;

    // First call: truncated tool-call (finish_reason=length, incomplete args)
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(
            tool_call_response_length_truncated("echo", r#"{"input": "he"#),
        ))
        .up_to_n_times(1)
        .mount(&server)
        .await;

    // Second call: model recovers with a text reply
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(text_response("I'll retry")))
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new();
    reg.register(Arc::new(EchoTool)).await.or_fail();
    let out = complete_with_tools(
        &http,
        &reg,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "echo something")],
        &default_opts(server.uri()),
    )
    .await
    .or_fail_with("should not fail — truncation must be soft-errored to model, not kill the turn");

    assert_eq!(out.content.as_deref(), Some("I'll retry"));
}

// ---------------------------------------------------------------------------
// Concurrent complete_with_tools calls share the same HttpClient
// ---------------------------------------------------------------------------

#[tokio::test]
async fn concurrent_completions_all_succeed() {
    let server = MockServer::start().await;
    let count = Arc::new(AtomicU32::new(0));
    let c = Arc::clone(&count);
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |_: &wiremock::Request| {
            c.fetch_add(1, Ordering::SeqCst);
            ResponseTemplate::new(200).set_body_json(text_response("hi"))
        })
        .mount(&server)
        .await;

    let http = Arc::new(HttpClient::new(ClientConfig::default()).or_fail());
    let reg = Arc::new(ToolRegistry::new());
    let opts = Arc::new(default_opts(server.uri()));

    let handles: Vec<_> = (0..8)
        .map(|_| {
            let http = Arc::clone(&http);
            let reg = Arc::clone(&reg);
            let opts = Arc::clone(&opts);
            tokio::spawn(async move {
                complete_with_tools(
                    &http,
                    &reg,
                    &HookRegistry::new(),
                    &GuardrailRegistry::new(),
                    vec![ChatMessage::text("user", "hi")],
                    &opts,
                )
                .await
                .or_fail()
            })
        })
        .collect();

    let results = futures_util::future::join_all(handles).await;
    assert_eq!(results.len(), 8);
    for r in results {
        assert_eq!(r.or_fail().content.as_deref(), Some("hi"));
    }
    assert_eq!(count.load(Ordering::SeqCst), 8);
}

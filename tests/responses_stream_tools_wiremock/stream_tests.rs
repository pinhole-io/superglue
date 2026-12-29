use super::*;

#[tokio::test]
async fn responses_stream_content_part_done_only_text() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(move |_req: &wiremock::Request| {
            ResponseTemplate::new(200)
                .set_body_raw(content_part_done_text_round_sse(), "text/event-stream")
        })
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let opts = superglue::chat::ChatOptions {
        base_url: server.uri(),
        api_key: secrecy::SecretString::from("sk-test".to_string()),
        model: "openai:mock".into(),
        max_tool_rounds: 4,
        ..Default::default()
    };

    let mut deltas = Vec::new();
    let out = stream_complete_with_tools(
        &http,
        &ToolRegistry::new(),
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "hi")],
        &opts,
        StreamCallbacks::new(|d| deltas.push(d), |_r| {}),
    )
    .await
    .or_fail();

    assert_eq!(out.content, "hello from content part");
    assert_eq!(out.rounds, 1);
    assert_eq!(deltas.join(""), "hello from content part");
}

#[tokio::test]
async fn responses_stream_response_failed_returns_error() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(move |_req: &wiremock::Request| {
            ResponseTemplate::new(200).set_body_raw(response_failed_sse(), "text/event-stream")
        })
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let opts = superglue::chat::ChatOptions {
        base_url: server.uri(),
        api_key: secrecy::SecretString::from("sk-test".to_string()),
        model: "openai:mock".into(),
        max_tool_rounds: 4,
        ..Default::default()
    };

    let err = stream_complete_with_tools(
        &http,
        &ToolRegistry::new(),
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "hi")],
        &opts,
        StreamCallbacks::new(|_d| {}, |_r| {}),
    )
    .await
    .err_or_fail();

    let msg = err.to_string();
    assert!(
        msg.contains("invalid_request_error"),
        "expected error code in message, got: {msg}"
    );
    assert!(
        msg.contains("context window"),
        "expected error message in output, got: {msg}"
    );
}

#[tokio::test]
async fn responses_stream_boundary_injects_message_and_resets_chain() {
    let server = MockServer::start().await;
    let captured = Arc::new(std::sync::Mutex::new(Vec::<serde_json::Value>::new()));
    let captured2 = Arc::clone(&captured);
    let n = Arc::new(AtomicU32::new(0));
    let n2 = Arc::clone(&n);
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(move |req: &wiremock::Request| {
            let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap_or_default();
            captured2.lock().or_fail().push(body);
            let i = n2.fetch_add(1, Ordering::SeqCst);
            let sse = if i == 0 {
                tool_round_sse()
            } else {
                text_round_sse()
            };
            ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream")
        })
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new();
    reg.register(Arc::new(EchoTool)).await.or_fail();

    let opts = superglue::chat::ChatOptions {
        base_url: server.uri(),
        api_key: secrecy::SecretString::from("sk-test".to_string()),
        model: "openai:gpt-6.3-astra".into(),
        max_tool_rounds: 4,
        reasoning_effort: Some("none".into()),
        volatile_suffix_blocks: Some(vec![superglue::chat::SystemPromptBlock::uncached(
            "context",
        )]),
        ..Default::default()
    };

    let boundary_calls = Arc::new(AtomicU32::new(0));
    let boundary_calls_hook = Arc::clone(&boundary_calls);
    let boundary: superglue::chat::RoundBoundary = Arc::new(move || {
        let calls = Arc::clone(&boundary_calls_hook);
        Box::pin(async move {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(vec![ChatMessage::text("user", "steered on responses")])
        })
    });

    let out = stream_complete_with_tools_at_boundary(
        &http,
        &reg,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "go")],
        &opts,
        StreamToolHandlers {
            callbacks: StreamCallbacks::new(|_d| {}, |_r| {}),
            round_boundary: Some(boundary),
        },
    )
    .await
    .or_fail();

    assert_eq!(out.content, "done");
    assert_eq!(out.rounds, 2);
    assert_eq!(boundary_calls.load(Ordering::SeqCst), 1);

    let bodies = captured.lock().or_fail();
    assert_eq!(bodies.len(), 2);
    assert_eq!(bodies[0]["reasoning"]["effort"], "low");
    assert!(bodies[1].get("previous_response_id").is_none());
    let round2_input = bodies[1]["input"]
        .as_array()
        .or_fail_with("round 2 input array");
    assert_eq!(
        round2_input[0]["content"],
        "<turn_context>\ncontext\n</turn_context>\n\ngo"
    );
    assert_eq!(
        out.messages[0].content.as_ref().and_then(|c| c.as_text()),
        Some("go")
    );
    assert!(
        round2_input.iter().any(|item| {
            item["type"] == "message"
                && item["role"] == "user"
                && item["content"] == "steered on responses"
        }),
        "round 2 input must include steered message: {round2_input:?}"
    );
}

#[tokio::test]
async fn responses_stream_answer_after_tool_cap_closes_without_tools() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(|req: &wiremock::Request| {
            let body: serde_json::Value = serde_json::from_slice(&req.body).or_fail();
            let sse = if body.get("tools").is_some() {
                tool_round_sse()
            } else {
                text_round_sse()
            };
            ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream")
        })
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new();
    reg.register(Arc::new(EchoTool)).await.or_fail();
    let opts = superglue::chat::ChatOptions {
        base_url: server.uri(),
        api_key: secrecy::SecretString::from("sk-test".to_string()),
        model: "openai:mock".into(),
        max_tool_rounds: 1,
        answer_after_tool_cap: true,
        ..Default::default()
    };

    let out = stream_complete_with_tools(
        &http,
        &reg,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "go")],
        &opts,
        StreamCallbacks::new(|_| {}, |_| {}),
    )
    .await
    .or_fail();

    assert_eq!(out.content, "done");
    assert_eq!(out.rounds, 2);
}

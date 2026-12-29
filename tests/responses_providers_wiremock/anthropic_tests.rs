use super::*;

#[tokio::test]
async fn anthropic_responses_stream_text() {
    let server = MockServer::start().await;
    let mut body = String::new();
    body.push_str(&format!(
        "data: {}\n\n",
        json!({
            "type": "message_start",
            "message": { "usage": { "input_tokens": 5, "output_tokens": 0 } }
        })
    ));
    body.push_str(&format!(
        "data: {}\n\n",
        json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": { "type": "text_delta", "text": "Hi" }
        })
    ));
    body.push_str(&format!(
        "data: {}\n\n",
        json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": { "type": "text_delta", "text": " there" }
        })
    ));
    body.push_str(&format!("data: {}\n\n", json!({ "type": "message_stop" })));

    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"))
        .mount(&server)
        .await;

    let mut deltas = Vec::new();
    let out = stream_response(
        &http_client(),
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        "hi",
        &provider_opts(
            &server.uri(),
            ProviderId::Anthropic,
            "anthropic:claude-sonnet-4-20250514",
        ),
        |d| deltas.push(d),
    )
    .await
    .or_fail();

    assert_eq!(deltas, ["Hi", " there"]);
    assert_eq!(out.content, "Hi there");
}

#[tokio::test]
async fn anthropic_responses_preserves_thinking_blocks_after_tool_round() {
    let server = MockServer::start().await;
    let n = Arc::new(AtomicU32::new(0));
    let counter = Arc::clone(&n);
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(move |req: &wiremock::Request| {
            let i = counter.fetch_add(1, Ordering::SeqCst);
            let body: Value = serde_json::from_slice(&req.body).unwrap_or(json!({}));
            if i > 0 {
                let messages = body
                    .get("messages")
                    .and_then(|m| m.as_array())
                    .or_fail_with("messages");
                let has_thinking = messages.iter().any(|m| {
                    m.get("content")
                        .and_then(|c| c.as_array())
                        .is_some_and(|blocks| {
                            blocks
                                .iter()
                                .any(|b| b.get("type").and_then(|t| t.as_str()) == Some("thinking"))
                        })
                });
                let has_tool_use = messages.iter().any(|m| {
                    m.get("content")
                        .and_then(|c| c.as_array())
                        .is_some_and(|blocks| {
                            blocks
                                .iter()
                                .any(|b| b.get("type").and_then(|t| t.as_str()) == Some("tool_use"))
                        })
                });
                assert!(
                    has_thinking,
                    "second round must preserve thinking blocks: {messages:?}"
                );
                assert!(
                    has_tool_use,
                    "second round must preserve tool_use blocks: {messages:?}"
                );
            }
            let resp = if i == 0 {
                anthropic_thinking_tool_response()
            } else {
                anthropic_text_response()
            };
            ResponseTemplate::new(200).set_body_json(resp)
        })
        .mount(&server)
        .await;

    let reg = ToolRegistry::new();
    reg.register(Arc::new(EchoTool)).await.or_fail();

    let out = complete_with_tools(
        &http_client(),
        &reg,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        "echo with thinking",
        &provider_opts(
            &server.uri(),
            ProviderId::Anthropic,
            "anthropic:claude-sonnet-4-20250514",
        ),
    )
    .await
    .or_fail();

    assert_eq!(out.content.as_deref(), Some("hello anthropic responses"));
    assert_eq!(out.rounds, 2);
    assert!(n.load(Ordering::SeqCst) >= 2);
}

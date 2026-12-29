use super::*;

#[tokio::test]
async fn condense_tool_messages_keeps_unprofitable_round() {
    let server = MockServer::start().await;
    let n = Arc::new(AtomicU32::new(0));
    let n2 = Arc::clone(&n);
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |_req: &wiremock::Request| {
            let i = n2.fetch_add(1, Ordering::SeqCst);
            let body = if i == 0 {
                weather_tool_call_response()
            } else {
                final_text_response()
            };
            ResponseTemplate::new(200).set_body_json(body)
        })
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new();
    reg.register(Arc::new(WeatherTool)).await.or_fail();
    let events = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let emitter = StatusEmitter::new();
    emitter
        .subscribe(Arc::new(EventCollector {
            events: Arc::clone(&events),
        }))
        .await;

    let opts = ChatOptions {
        base_url: server.uri(),
        api_key: secrecy::SecretString::from("sk-test".to_string()),
        model: "mock".into(),
        max_tool_rounds: 4,
        condense_tool_messages: true,
        status_emitter: Some(Arc::new(emitter)),
        ..Default::default()
    };

    let out = complete_with_tools(
        &http,
        &reg,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "Weather in Paris")],
        &opts,
    )
    .await
    .or_fail();

    // A one-call weather round is not cheaper after the [Tool Results] rewrite, so
    // context_ops keeps the original assistant + tool messages.
    assert!(out.messages.iter().any(|m| {
        m.role == "tool"
            && m.content
                .as_ref()
                .and_then(|c| c.as_text())
                .is_some_and(|t| t.contains("72"))
    }));
    let tool_starts = events
        .lock()
        .await
        .iter()
        .filter(|event| event.kind == ProcessEventKind::ToolCallStart)
        .count();
    assert_eq!(tool_starts, 1);
}

#[test]
fn summarize_context_config_defaults_match_gluellm() {
    let cfg = SummarizeContextConfig::default();
    assert!(!cfg.enabled);
    assert_eq!(cfg.threshold, 20);
    assert_eq!(cfg.keep_recent, 6);
}

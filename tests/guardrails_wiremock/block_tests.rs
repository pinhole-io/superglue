use super::*;

// ---------------------------------------------------------------------------
// 7. max_length_guardrail_truncates_output
// ---------------------------------------------------------------------------

/// MaxLengthGuardrail with Truncate strategy shortens long output.
#[tokio::test]
async fn max_length_guardrail_truncates_output() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(text_response("this is a very long response")),
        )
        .mount(&server)
        .await;

    let guardrails = GuardrailRegistry::new();
    guardrails
        .add_output(GuardrailConfig {
            name: "max-output".into(),
            handler: Arc::new(MaxLengthGuardrail::new(
                None,
                Some(10),
                LengthStrategy::Truncate,
            )),
        })
        .await;

    let messages = vec![ChatMessage::text("user", "tell me something")];
    let outcome = complete_with_tools(
        &http(),
        &ToolRegistry::new(),
        &HookRegistry::new(),
        &guardrails,
        messages,
        &opts(server.uri()),
    )
    .await
    .or_fail();

    let content = outcome.content.or_fail();
    assert!(
        content.len() <= 10,
        "content should be truncated to 10 chars, got: {content:?}"
    );
}

// ---------------------------------------------------------------------------
// 8. stream_input_guardrail_blocks
// ---------------------------------------------------------------------------

/// Input guardrail blocks a streaming request before the HTTP call is made.
#[tokio::test]
async fn stream_input_guardrail_blocks() {
    let server = MockServer::start().await;
    // No mock — stream should never start.

    let guardrails = GuardrailRegistry::new();
    guardrails
        .add_input(GuardrailConfig {
            name: "blocklist".into(),
            handler: Arc::new(
                BlocklistGuardrail::new(&["forbidden"], BlocklistAction::Block)
                    .or_fail()
                    .for_stages([GuardrailStage::Input]),
            ),
        })
        .await;

    let messages = vec![ChatMessage::text("user", "say the forbidden word please")];
    let result = stream_complete(
        &http(),
        &HookRegistry::new(),
        &guardrails,
        messages,
        &opts(server.uri()),
        |_| {},
    )
    .await;

    assert!(result.is_err());
    let err = result.err_or_fail();
    assert!(matches!(
        err.root_cause(),
        ChatError::Guardrail(GuardrailError {
            stage: GuardrailStage::Input,
            ..
        })
    ));
    assert_eq!(server.received_requests().await.or_fail().len(), 0);
}

// ---------------------------------------------------------------------------
// 9. batch_input_guardrail_blocks_item
// ---------------------------------------------------------------------------

/// When one item in a batch is blocked by an input guardrail, it becomes a
/// failed BatchResult while other items complete normally (Continue strategy).
#[tokio::test]
async fn batch_input_guardrail_blocks_item() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(text_response("ok")))
        .mount(&server)
        .await;

    let guardrails = Arc::new(GuardrailRegistry::new());
    guardrails
        .add_input(GuardrailConfig {
            name: "blocklist".into(),
            handler: Arc::new(
                BlocklistGuardrail::new(&["blocked"], BlocklistAction::Block)
                    .or_fail()
                    .for_stages([GuardrailStage::Input]),
            ),
        })
        .await;

    let requests = vec![
        BatchRequest::new("this is fine"),
        BatchRequest::new("this is blocked content"),
        BatchRequest::new("this is also fine"),
    ];

    let config = BatchConfig {
        max_concurrent: 3,
        error_strategy: ErrorStrategy::Continue,
        ..Default::default()
    };
    let http = Arc::new(HttpClient::new(ClientConfig::default()).or_fail());
    let registry = Arc::new(ToolRegistry::new());
    let hooks = Arc::new(HookRegistry::new());

    let resp = batch_complete(
        http,
        registry,
        hooks,
        guardrails,
        requests,
        &opts(server.uri()),
        config,
    )
    .await
    .or_fail();

    assert_eq!(resp.total_requests, 3);
    assert_eq!(resp.successful, 2, "two items should succeed");
    assert_eq!(resp.failed, 1, "one item should be blocked");

    let blocked = resp.results.iter().find(|r| r.error.is_some());
    assert!(blocked.is_some(), "one result should have an error");
    let err_msg = blocked.or_fail().error.as_deref().or_fail();
    assert!(
        err_msg.contains("guardrail") || err_msg.contains("blocked"),
        "error should mention guardrail: {err_msg}"
    );
}

#[tokio::test]
pub(crate) async fn custom_handler_blocks() {
    let server = MockServer::start().await;

    let guardrails = GuardrailRegistry::new();
    guardrails
        .add_input(GuardrailConfig {
            name: "custom-checker".into(),
            handler: Arc::new(LengthChecker(5)),
        })
        .await;

    let messages = vec![ChatMessage::text("user", "a long user message")];
    let result = complete_with_tools(
        &http(),
        &ToolRegistry::new(),
        &HookRegistry::new(),
        &guardrails,
        messages,
        &opts(server.uri()),
    )
    .await;

    assert!(result.is_err());
    let err = result.err_or_fail();
    assert!(matches!(
        err.root_cause(),
        ChatError::Guardrail(GuardrailError {
            stage: GuardrailStage::Input,
            ..
        })
    ));
    assert_eq!(server.received_requests().await.or_fail().len(), 0);
}

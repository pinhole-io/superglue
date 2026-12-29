use super::*;

#[tokio::test]
async fn system_prompt_is_prepended() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(text_only_response()))
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new();
    let opts = ChatOptions {
        base_url: server.uri(),
        api_key: secrecy::SecretString::from("sk-test".to_string()),
        model: "mock".into(),
        max_tool_rounds: 4,
        system_prompt: Some("You are helpful.".into()),
        ..Default::default()
    };
    let messages = vec![ChatMessage::text("user", "hi")];
    let out = complete_with_tools(
        &http,
        &reg,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        messages,
        &opts,
    )
    .await
    .or_fail();
    assert_eq!(out.content.as_deref(), Some("hello"));
    assert_eq!(out.messages.len(), 2);
    assert!(!out.messages.iter().any(|m| m.role == "system"));
}

#[tokio::test]
async fn conversation_accumulates_two_user_turns() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(text_only_response()))
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new();
    let opts = ChatOptions {
        base_url: server.uri(),
        api_key: secrecy::SecretString::from("sk-test".to_string()),
        model: "mock".into(),
        max_tool_rounds: 4,
        ..Default::default()
    };
    let mut conv = Conversation::new();
    conv.push_user("first");
    let o1 = conv
        .complete(
            &http,
            &reg,
            &HookRegistry::new(),
            &GuardrailRegistry::new(),
            &opts,
        )
        .await
        .or_fail();
    assert_eq!(o1.content.as_deref(), Some("hello"));
    assert_eq!(conv.messages.len(), 2);

    conv.push_user("second");
    let o2 = conv
        .complete(
            &http,
            &reg,
            &HookRegistry::new(),
            &GuardrailRegistry::new(),
            &opts,
        )
        .await
        .or_fail();
    assert_eq!(o2.content.as_deref(), Some("hello"));
    assert_eq!(conv.messages.len(), 4);
    assert_eq!(conv.messages[0].role, "user");
    assert_eq!(conv.messages[1].role, "assistant");
    assert_eq!(conv.messages[2].role, "user");
    assert_eq!(conv.messages[3].role, "assistant");
}

#[tokio::test]
async fn multipart_content_message() {
    // Verify MessageContent::Parts serialises correctly.
    use superglue::openai::{ContentPart, ImageUrl};
    let msg = ChatMessage {
        role: "user".into(),
        content: Some(MessageContent::Parts(vec![
            ContentPart::Text {
                text: "Describe this image".into(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "https://example.com/img.png".into(),
                    detail: None,
                },
            },
        ])),
        tool_calls: None,
        tool_call_id: None,
        name: None,
        refusal: None,
        provider_blocks: None,
    };
    let v = serde_json::to_value(&msg).or_fail();
    let parts = v["content"].as_array().or_fail();
    assert_eq!(parts[0]["type"], "text");
    assert_eq!(parts[1]["type"], "image_url");
}

#[tokio::test]
async fn stream_complete_delivers_tokens() {
    let server = MockServer::start().await;
    let words = ["Hello", ", ", "world", "!"];
    let body = sse_body(&words);

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"))
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let options = superglue::chat::ChatOptions {
        base_url: server.uri(),
        api_key: secrecy::SecretString::from("test".to_string()),
        model: "mock".into(),
        ..Default::default()
    };
    let messages = vec![superglue::openai::ChatMessage::text("user", "hi")];

    let mut received = Vec::new();
    let outcome = superglue::chat::stream_complete(
        &http,
        &superglue::hooks::HookRegistry::new(),
        &GuardrailRegistry::new(),
        messages,
        &options,
        |delta| received.push(delta),
    )
    .await
    .or_fail();

    assert_eq!(received, words);
    assert_eq!(outcome.content, "Hello, world!");
    assert_eq!(outcome.finish_reason.as_deref(), Some("stop"));
    assert!(outcome.usage.is_some());
}

// ---------------------------------------------------------------------------
// Parallel tool dispatch
// ---------------------------------------------------------------------------

/// Two tool calls returned in a single LLM response — both execute concurrently
/// (driven by join_all) and appear as two tool-role messages in the next request.
/// The whole exchange completes in exactly 2 completion rounds.
#[tokio::test]
async fn parallel_tool_calls_complete_in_one_round() {
    let server = MockServer::start().await;

    // First response: two tool calls simultaneously.
    let two_tool_calls = serde_json::json!({
        "id": "chatcmpl-parallel",
        "model": "mock",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    {
                        "id": "call_a",
                        "type": "function",
                        "function": { "name": "echo", "arguments": "{\"v\":1}" }
                    },
                    {
                        "id": "call_b",
                        "type": "function",
                        "function": { "name": "echo", "arguments": "{\"v\":2}" }
                    }
                ]
            },
            "finish_reason": "tool_calls"
        }]
    });

    // Second response: final text after both tool results.
    let final_text = serde_json::json!({
        "id": "chatcmpl-final",
        "model": "mock",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": "both done" },
            "finish_reason": "stop"
        }]
    });

    // First registered = higher priority: fires once (two-tool round).
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(two_tool_calls))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    // Fallback: final text response.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(final_text))
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new();
    reg.register(Arc::new(EchoTool)).await.or_fail();

    let opts = ChatOptions {
        base_url: server.uri(),
        api_key: secrecy::SecretString::from("sk-test".to_string()),
        model: "mock".into(),
        max_tool_rounds: 8,
        ..Default::default()
    };

    let out = complete_with_tools(
        &http,
        &reg,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "go")],
        &opts,
    )
    .await
    .or_fail();

    assert_eq!(out.content.as_deref(), Some("both done"));
    assert_eq!(
        out.rounds, 2,
        "two rounds: one tool-call round + one final-text round"
    );
}

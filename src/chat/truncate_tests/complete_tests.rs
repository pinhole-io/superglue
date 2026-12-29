use super::*;

#[tokio::test]
async fn complete_with_tools_returns_a_transcript_without_turn_context() {
    use crate::http::{ClientConfig, HttpClient};
    use crate::providers::{ProviderCredentials, ProviderId};
    use std::sync::Arc;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4o-mini",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop"
            }]
        })))
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail_with("http");
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::OpenAi, "test-key");
    creds.insert_base_url(ProviderId::OpenAi, server.uri());
    let options = super::super::ChatOptions {
        base_url: server.uri(),
        model: "openai:gpt-4o-mini".into(),
        provider_credentials: Some(Arc::new(creds)),
        max_tool_rounds: 1,
        ..turn_options(&["context"])
    };

    let outcome = super::super::complete_with_tools(
        &http,
        &crate::tools::ToolRegistry::new(),
        &crate::hooks::HookRegistry::new(),
        &crate::guardrails::GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "wake up")],
        &options,
    )
    .await
    .or_fail_with("complete_with_tools");

    let requests = server.received_requests().await.or_fail_with("requests");
    let body: serde_json::Value =
        serde_json::from_slice(&requests[0].body).or_fail_with("json body");
    assert_eq!(
        body["messages"][1]["content"],
        "<turn_context>\ncontext\n</turn_context>\n\nwake up"
    );
    assert_eq!(outcome.messages.len(), 2);
    assert_eq!(content_of(&outcome.messages[0]), Some("wake up"));
    assert_eq!(content_of(&outcome.messages[1]), Some("ok"));
}

#[tokio::test]
async fn stream_complete_sends_volatile_suffix_blocks() {
    use crate::http::{ClientConfig, HttpClient};
    use crate::providers::{ProviderCredentials, ProviderId};
    use std::sync::Arc;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let server = MockServer::start().await;
    let sse = concat!(
        "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":0,",
        "\"model\":\"gpt-4o-mini\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",",
        "\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse),
        )
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail_with("http");
    let hooks = crate::hooks::HookRegistry::new();
    let guardrails = crate::guardrails::GuardrailRegistry::new();
    let mut options =
        super::super::ChatOptions::new(server.uri(), "test-key", "openai:gpt-4o-mini");
    options.system_prompt_blocks = Some(vec![super::super::SystemPromptBlock::cached("base")]);
    options.volatile_suffix_blocks = Some(vec![super::super::SystemPromptBlock::uncached(
        "role: check fresno weather",
    )]);
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::OpenAi, "test-key");
    creds.insert_base_url(ProviderId::OpenAi, server.uri());
    options.provider_credentials = Some(Arc::new(creds));

    let outcome = super::super::stream_complete(
        &http,
        &hooks,
        &guardrails,
        vec![ChatMessage::text("user", "wake up")],
        &options,
        |_| {},
    )
    .await
    .or_fail_with("stream_complete");
    assert_eq!(outcome.content, "ok");

    let requests = server.received_requests().await.or_fail_with("requests");
    assert_eq!(requests.len(), 1);
    let body: serde_json::Value =
        serde_json::from_slice(&requests[0].body).or_fail_with("json body");
    let msgs = body["messages"].as_array().or_fail_with("messages array");
    assert_eq!(msgs.len(), 2);
    assert_eq!(msgs[0]["role"], "system");
    assert_eq!(msgs[0]["content"], "base");
    assert_eq!(msgs[1]["role"], "user");
    assert_eq!(
        msgs[1]["content"],
        "<turn_context>\nrole: check fresno weather\n</turn_context>\n\nwake up"
    );
}

#[test]
fn prompt_prefix_hash_ignores_volatile_suffix() {
    let mut stable = super::super::ChatOptions::new("https://api.openai.com", "k", "m");
    stable.system_prompt_blocks = Some(vec![super::super::SystemPromptBlock::cached("base")]);
    let mut with_tail = stable.clone();
    with_tail.volatile_suffix_blocks =
        Some(vec![super::super::SystemPromptBlock::uncached("todos v2")]);
    let tools = ["read", "write"];
    assert_eq!(
        super::super::prompt_prefix_hash(&stable, &tools),
        super::super::prompt_prefix_hash(&with_tail, &tools)
    );
    with_tail.system_prompt_blocks = Some(vec![super::super::SystemPromptBlock::cached(
        "base changed",
    )]);
    assert_ne!(
        super::super::prompt_prefix_hash(&stable, &tools),
        super::super::prompt_prefix_hash(&with_tail, &tools)
    );
}

#[test]
fn fail_partial_wraps_cause_with_messages() {
    let messages = vec![
        ChatMessage::text("user", "hello"),
        ChatMessage::text("assistant", "partial"),
    ];
    let err = super::super::fail_partial(super::super::ChatError::MaxToolRounds(3), &messages, 0);
    let partial = err.partial_messages().or_fail_with("partial messages");
    assert_eq!(partial.len(), 2);
    assert!(matches!(
        err.root_cause(),
        super::super::ChatError::MaxToolRounds(3)
    ));
    assert_eq!(err.to_string(), "exceeded max tool rounds (3)");
}

#[test]
fn fail_partial_keeps_messages_on_cancel() {
    let messages = vec![
        ChatMessage::text("user", "hello"),
        ChatMessage::text("assistant", "partial"),
    ];
    let err = super::super::fail_partial(super::super::ChatError::Cancelled, &messages, 0);
    assert!(err.is_cancelled());
    let partial = err.partial_messages().or_fail_with("partial messages");
    assert_eq!(partial.len(), 2);
    assert_eq!(err.to_string(), "request cancelled");
}

#[test]
fn detects_transient_stream_stalls() {
    assert!(super::super::detail_is_transient_stream_stall(
        "HTTP request failed: error decoding response body"
    ));
    assert!(super::super::detail_is_transient_stream_stall(
        "operation timed out"
    ));
    assert!(super::super::detail_is_transient_stream_stall(
        "connection reset"
    ));
    assert!(!super::super::detail_is_transient_stream_stall(
        "HTTP 400: invalid_request"
    ));
}

#[test]
fn retries_stalled_round_only_before_tokens() {
    let err = super::super::ChatError::Api("error decoding response body".into());
    assert!(super::super::should_retry_stalled_stream_round(
        &err, 0, "", false
    ));
    assert!(super::super::should_retry_stalled_stream_round(
        &err, 1, "", false
    ));
    assert!(!super::super::should_retry_stalled_stream_round(
        &err, 2, "", false
    ));
    assert!(!super::super::should_retry_stalled_stream_round(
        &err, 0, "hello", false
    ));
    assert!(!super::super::should_retry_stalled_stream_round(
        &err, 0, "", true
    ));
    assert!(!super::super::should_retry_stalled_stream_round(
        &super::super::ChatError::Cancelled,
        0,
        "",
        false
    ));
}

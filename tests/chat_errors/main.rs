//! Error-path tests for `complete_with_tools`.
//!
//! Covers: HTTP error statuses, empty choices, malformed JSON in tool
//! arguments, unknown tools, options forwarding, concurrent calls, and
//! usage/finish_reason extraction.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use async_trait::async_trait;
use serde_json::{Value, json};
use superglue::chat::{ChatError, ChatOptions, complete_with_tools};
use superglue::fixture::{Fixture as _, FixtureError as _};
use superglue::guardrails::GuardrailRegistry;
use superglue::hooks::HookRegistry;
use superglue::http::{ClientConfig, HttpClient};
use superglue::openai::ChatMessage;
use superglue::tools::{Tool, ToolInvokeError, ToolRegistry, ToolSpec};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

mod reason_tests;

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn default_opts(base_url: String) -> ChatOptions {
    ChatOptions {
        base_url,
        api_key: secrecy::SecretString::from("sk-test".to_string()),
        model: "mock".into(),
        max_tool_rounds: 8,
        ..Default::default()
    }
}

fn text_response(content: &str) -> serde_json::Value {
    json!({
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "mock",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
    })
}

fn tool_call_response(tool: &str, args: &str) -> serde_json::Value {
    json!({
        "id": "chatcmpl-tool",
        "model": "mock",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": tool, "arguments": args}
                }]
            },
            "finish_reason": "tool_calls"
        }]
    })
}

fn tool_call_response_length_truncated(tool: &str, args: &str) -> serde_json::Value {
    json!({
        "id": "chatcmpl-tool-trunc",
        "model": "mock",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_trunc",
                    "type": "function",
                    "function": {"name": tool, "arguments": args}
                }]
            },
            "finish_reason": "length"
        }]
    })
}

struct EchoTool;

#[async_trait]
impl Tool for EchoTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "echo".into(),
            description: None,
            parameters_schema: json!({"type": "object"}),
            static_tool: false,
        }
    }
    async fn call(&self, args: Value) -> Result<Value, ToolInvokeError> {
        Ok(json!({"echo": args}))
    }
}

struct ErrorTool;

#[async_trait]
impl Tool for ErrorTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "error_tool".into(),
            description: None,
            parameters_schema: json!({}),
            static_tool: false,
        }
    }
    async fn call(&self, _: Value) -> Result<Value, ToolInvokeError> {
        Err(ToolInvokeError::handler("boom", Some("ERR".into())))
    }
}

// ---------------------------------------------------------------------------
// HTTP error statuses from the LLM endpoint
// ---------------------------------------------------------------------------

#[tokio::test]
async fn http_401_returns_error() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(401).set_body_string("Unauthorized"))
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new();
    let err = complete_with_tools(
        &http,
        &reg,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "hi")],
        &default_opts(server.uri()),
    )
    .await
    .err_or_fail();
    assert!(
        matches!(err.root_cause(), ChatError::Http(_)),
        "expected Http error, got {err:?}"
    );
}

#[tokio::test]
async fn http_403_returns_error_not_retried() {
    let server = MockServer::start().await;
    let count = Arc::new(AtomicU32::new(0));
    let c = Arc::clone(&count);
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |_: &wiremock::Request| {
            c.fetch_add(1, Ordering::SeqCst);
            ResponseTemplate::new(403).set_body_string("Forbidden")
        })
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new();
    let err = complete_with_tools(
        &http,
        &reg,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "hi")],
        &default_opts(server.uri()),
    )
    .await
    .err_or_fail();
    assert!(matches!(err.root_cause(), ChatError::Http(_)));
    assert_eq!(count.load(Ordering::SeqCst), 1, "403 must not be retried");
}

#[tokio::test]
async fn http_500_returns_error_not_retried() {
    let server = MockServer::start().await;
    let count = Arc::new(AtomicU32::new(0));
    let c = Arc::clone(&count);
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |_: &wiremock::Request| {
            c.fetch_add(1, Ordering::SeqCst);
            ResponseTemplate::new(500).set_body_string("Server error")
        })
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new();
    complete_with_tools(
        &http,
        &reg,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "hi")],
        &default_opts(server.uri()),
    )
    .await
    .err_or_fail();
    assert_eq!(count.load(Ordering::SeqCst), 1, "500 must not be retried");
}

#[tokio::test]
async fn http_429_is_retried_and_eventually_succeeds() {
    let server = MockServer::start().await;
    let count = Arc::new(AtomicU32::new(0));
    let c = Arc::clone(&count);
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |_: &wiremock::Request| {
            let n = c.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                ResponseTemplate::new(429).set_body_string("Rate limited")
            } else {
                ResponseTemplate::new(200).set_body_json(text_response("ok"))
            }
        })
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new();
    let out = complete_with_tools(
        &http,
        &reg,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "hi")],
        &default_opts(server.uri()),
    )
    .await
    .or_fail();
    assert_eq!(out.content.as_deref(), Some("ok"));
    assert_eq!(count.load(Ordering::SeqCst), 2);
}

// ---------------------------------------------------------------------------
// Empty choices
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_choices_returns_no_choice_error() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "chatcmpl-empty",
            "model": "mock",
            "choices": []
        })))
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new();
    let err = complete_with_tools(
        &http,
        &reg,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "hi")],
        &default_opts(server.uri()),
    )
    .await
    .err_or_fail();
    assert!(
        matches!(err.root_cause(), ChatError::NoChoice),
        "got {err:?}"
    );
}

// ---------------------------------------------------------------------------
// Malformed JSON in tool arguments
// ---------------------------------------------------------------------------

#[tokio::test]
async fn malformed_tool_args_returns_error_to_model_not_turn_failure() {
    // When the LLM emits malformed tool-call JSON the error is returned as a
    // soft tool-result message so the model can retry, rather than killing the
    // turn immediately with ChatError::Serde.
    //
    // Since the mock always returns the same bad call the loop exhausts its
    // rounds, but the turn should NOT fail with Serde — it fails with MaxToolRounds
    // (or a text reply if the model recovers), never with a Serde parse error.
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(tool_call_response("echo", "NOT VALID JSON {{{")),
        )
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new();
    reg.register(Arc::new(EchoTool)).await.or_fail();
    let result = complete_with_tools(
        &http,
        &reg,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "call echo")],
        &default_opts(server.uri()),
    )
    .await;
    assert!(
        !matches!(
            result.as_ref().err().map(|e| e.root_cause()),
            Some(ChatError::Serde(_))
        ),
        "malformed tool args should not propagate as ChatError::Serde; got {result:?}"
    );
    // The mock keeps returning bad args so the run exhausts rounds.
    assert!(
        matches!(
            result.as_ref().err().map(|e| e.root_cause()),
            Some(ChatError::MaxToolRounds(_))
        ) || result.is_ok(),
        "expected MaxToolRounds or success (model recovers), got {result:?}"
    );
}

// ---------------------------------------------------------------------------
// Unknown tool name
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unknown_tool_returns_error_to_model() {
    let hits = Arc::new(AtomicU32::new(0));
    let hits_for_mock = Arc::clone(&hits);
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |_req: &wiremock::Request| {
            let n = hits_for_mock.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                ResponseTemplate::new(200).set_body_json(tool_call_response("not_a_tool", "{}"))
            } else {
                ResponseTemplate::new(200).set_body_json(text_response("recovered"))
            }
        })
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new();
    reg.register(Arc::new(EchoTool)).await.or_fail();
    let outcome = complete_with_tools(
        &http,
        &reg,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "call missing")],
        &default_opts(server.uri()),
    )
    .await
    .or_fail_with("unknown tool must not end the turn");

    assert_eq!(outcome.content.as_deref(), Some("recovered"));
    assert!(
        hits.load(Ordering::SeqCst) >= 2,
        "the model must get another round"
    );
    let tool_text = outcome
        .messages
        .iter()
        .find(|message| message.role == "tool")
        .and_then(|message| message.content.as_ref())
        .and_then(|content| content.as_text())
        .unwrap_or("");
    assert!(
        tool_text.contains("unknown tool: not_a_tool"),
        "got {tool_text}"
    );
    assert!(tool_text.contains("echo"), "got {tool_text}");
}

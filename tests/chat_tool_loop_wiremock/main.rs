//! Chat completions + tool loop against a mock OpenAI server.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use async_trait::async_trait;
use serde_json::json;
use superglue::chat::{ChatError, ChatOptions, Conversation, complete_with_tools};
use superglue::fixture::{Fixture as _, FixtureError as _};
use superglue::guardrails::GuardrailRegistry;
use superglue::hooks::HookRegistry;
use superglue::http::{ClientConfig, HttpClient};
use superglue::openai::{ChatMessage, MessageContent};
use superglue::tools::{Tool, ToolRegistry, ToolSpec};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

mod complete_tests;

struct EchoTool;

#[async_trait]
impl Tool for EchoTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "echo".to_string(),
            description: None,
            parameters_schema: json!({"type": "object"}),
            static_tool: false,
        }
    }

    async fn call(
        &self,
        arguments: serde_json::Value,
    ) -> Result<serde_json::Value, superglue::tools::ToolInvokeError> {
        Ok(json!({ "echo": arguments }))
    }
}

struct UnlockTool {
    available: Arc<AtomicBool>,
}

#[async_trait]
impl Tool for UnlockTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new("unlock", json!({"type": "object"}))
    }

    async fn call(
        &self,
        _arguments: serde_json::Value,
    ) -> Result<serde_json::Value, superglue::tools::ToolInvokeError> {
        self.available.store(true, Ordering::Release);
        Ok(json!({"ok": true}))
    }

    fn is_available(&self) -> bool {
        !self.available.load(Ordering::Acquire)
    }
}

struct UnlockedTool {
    available: Arc<AtomicBool>,
}

#[async_trait]
impl Tool for UnlockedTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new("unlocked", json!({"type": "object"}))
    }

    async fn call(
        &self,
        _arguments: serde_json::Value,
    ) -> Result<serde_json::Value, superglue::tools::ToolInvokeError> {
        Ok(json!({"ok": true}))
    }

    fn is_available(&self) -> bool {
        self.available.load(Ordering::Acquire)
    }
}

fn text_only_response() -> serde_json::Value {
    json!({
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "mock",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": "hello" },
            "finish_reason": "stop"
        }]
    })
}

fn tool_call_response() -> serde_json::Value {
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
                    "function": {
                        "name": "echo",
                        "arguments": "{\"x\":1}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    })
}

fn named_tool_call_response(name: &str) -> serde_json::Value {
    json!({
        "id": "chatcmpl-tool",
        "model": "mock",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_unlock",
                    "type": "function",
                    "function": {"name": name, "arguments": "{}"}
                }]
            },
            "finish_reason": "tool_calls"
        }]
    })
}

#[tokio::test]
async fn completion_text_only_no_tools() {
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
    assert_eq!(out.rounds, 1);
    assert_eq!(out.messages.len(), 2);
    assert_eq!(out.messages[0].role, "user");
    assert_eq!(out.messages[1].role, "assistant");
}

#[tokio::test]
async fn completion_tool_then_assistant_text() {
    let server = MockServer::start().await;
    let n = Arc::new(AtomicU32::new(0));
    let n2 = Arc::clone(&n);
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |_req: &wiremock::Request| {
            let i = n2.fetch_add(1, Ordering::SeqCst);
            let body = if i == 0 {
                tool_call_response()
            } else {
                text_only_response()
            };
            ResponseTemplate::new(200).set_body_json(body)
        })
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new();
    reg.register(std::sync::Arc::new(EchoTool)).await.or_fail();
    let opts = ChatOptions {
        base_url: server.uri(),
        api_key: secrecy::SecretString::from("sk-test".to_string()),
        model: "mock".into(),
        max_tool_rounds: 4,
        ..Default::default()
    };
    let messages = vec![ChatMessage::text("user", "use echo")];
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
    assert_eq!(out.rounds, 2);
    assert_eq!(out.messages.len(), 4);
    assert_eq!(out.messages[0].role, "user");
    assert_eq!(out.messages[1].role, "assistant");
    assert_eq!(out.messages[2].role, "tool");
    assert_eq!(out.messages[3].role, "assistant");
}

#[tokio::test]
async fn completion_refreshes_available_tools_after_a_tool_call() {
    let server = MockServer::start().await;
    let requests = Arc::new(std::sync::Mutex::new(Vec::<Vec<String>>::new()));
    let requests_for_mock = Arc::clone(&requests);
    let calls = Arc::new(AtomicU32::new(0));
    let calls_for_mock = Arc::clone(&calls);
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |request: &wiremock::Request| {
            let body: serde_json::Value =
                serde_json::from_slice(&request.body).or_fail_with("request JSON");
            let names = body["tools"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|tool| tool["function"]["name"].as_str().map(str::to_string))
                .collect();
            requests_for_mock
                .lock()
                .or_fail_with("requests lock")
                .push(names);
            let response = if calls_for_mock.fetch_add(1, Ordering::SeqCst) == 0 {
                named_tool_call_response("unlock")
            } else {
                text_only_response()
            };
            ResponseTemplate::new(200).set_body_json(response)
        })
        .mount(&server)
        .await;

    let available = Arc::new(AtomicBool::new(false));
    let registry = ToolRegistry::new();
    registry
        .register(Arc::new(UnlockTool {
            available: Arc::clone(&available),
        }))
        .await
        .or_fail();
    registry
        .register(Arc::new(UnlockedTool { available }))
        .await
        .or_fail();
    let options = ChatOptions {
        base_url: server.uri(),
        api_key: secrecy::SecretString::from("sk-test".to_string()),
        model: "mock".into(),
        max_tool_rounds: 4,
        ..Default::default()
    };

    let outcome = complete_with_tools(
        &HttpClient::new(ClientConfig::default()).or_fail(),
        &registry,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "unlock tools")],
        &options,
    )
    .await
    .or_fail();

    assert_eq!(outcome.rounds, 2);
    assert_eq!(
        *requests.lock().or_fail_with("requests lock"),
        vec![vec!["unlock".to_string()], vec!["unlocked".to_string()]]
    );
}

#[tokio::test]
async fn max_tool_rounds_returns_error() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(tool_call_response()))
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new();
    reg.register(std::sync::Arc::new(EchoTool)).await.or_fail();
    let opts = ChatOptions {
        base_url: server.uri(),
        api_key: secrecy::SecretString::from("sk-test".to_string()),
        model: "mock".into(),
        max_tool_rounds: 2,
        ..Default::default()
    };
    let messages = vec![ChatMessage::text("user", "loop")];
    let err = complete_with_tools(
        &http,
        &reg,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        messages,
        &opts,
    )
    .await
    .err_or_fail();
    assert!(matches!(err.root_cause(), ChatError::MaxToolRounds(2)));
}

// ---------------------------------------------------------------------------
// Streaming tests
// ---------------------------------------------------------------------------

fn sse_body(chunks: &[&str]) -> String {
    let mut body = String::new();
    for content in chunks {
        let data = serde_json::json!({
            "id": "chatcmpl-stream-test",
            "object": "chat.completion.chunk",
            "created": 1_700_000_000u64,
            "model": "mock",
            "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": null}]
        });
        body.push_str(&format!("data: {}\n\n", data));
    }
    // Final chunk with finish_reason + usage
    let final_chunk = serde_json::json!({
        "id": "chatcmpl-stream-test",
        "object": "chat.completion.chunk",
        "created": 1_700_000_000u64,
        "model": "mock",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    });
    body.push_str(&format!("data: {}\n\n", final_chunk));
    body.push_str("data: [DONE]\n\n");
    body
}

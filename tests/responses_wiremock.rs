//! Responses API wiremock integration tests.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use async_trait::async_trait;
use serde_json::json;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use superglue::chat::{ChatOptions, StreamCallbacks, SystemPromptBlock};
use superglue::fixture::Fixture as _;
use superglue::guardrails::GuardrailRegistry;
use superglue::hooks::HookRegistry;
use superglue::http::{ClientConfig, HttpClient};
use superglue::openai::ChatMessage;
use superglue::responses::{complete_with_tools, stream_complete_with_tools, stream_response};
use superglue::tools::{Tool, ToolRegistry, ToolSpec};

fn http_client() -> HttpClient {
    HttpClient::new(ClientConfig::default()).or_fail()
}

fn opts(base_url: String) -> ChatOptions {
    ChatOptions {
        base_url,
        api_key: secrecy::SecretString::from("sk-test".to_string()),
        model: "mock".into(),
        max_tool_rounds: 4,
        ..Default::default()
    }
}

fn text_response(content: &str) -> serde_json::Value {
    json!({
        "id": "resp_text",
        "output": [{
            "type": "message",
            "role": "assistant",
            "content": [{ "type": "output_text", "text": content }]
        }],
        "usage": { "input_tokens": 3, "output_tokens": 5, "total_tokens": 8 }
    })
}

fn tool_call_response() -> serde_json::Value {
    json!({
        "id": "resp_tool",
        "output": [{
            "type": "function_call",
            "call_id": "call_1",
            "name": "echo",
            "arguments": "{\"x\":1}"
        }]
    })
}

fn final_after_tool() -> serde_json::Value {
    json!({
        "id": "resp_final",
        "output": [{
            "type": "message",
            "role": "assistant",
            "content": [{ "type": "output_text", "text": "done" }]
        }],
        "usage": { "input_tokens": 10, "output_tokens": 2, "total_tokens": 12 }
    })
}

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

#[tokio::test]
async fn responses_text_only() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(text_response("hello responses")))
        .mount(&server)
        .await;

    let out = complete_with_tools(
        &http_client(),
        &ToolRegistry::new(),
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        "hi",
        &opts(server.uri()),
    )
    .await
    .or_fail();

    assert_eq!(out.content.as_deref(), Some("hello responses"));
    assert_eq!(out.rounds, 1);
    assert_eq!(out.id, "resp_text");
}

#[tokio::test]
async fn responses_tool_round_threads_previous_response_id() {
    let server = MockServer::start().await;
    let n = Arc::new(AtomicU32::new(0));
    let n2 = Arc::clone(&n);

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(move |req: &wiremock::Request| {
            let i = n2.fetch_add(1, Ordering::SeqCst);
            let body = serde_json::from_slice::<serde_json::Value>(&req.body).unwrap_or(json!({}));
            if i == 0 {
                assert!(body.get("previous_response_id").is_none());
                ResponseTemplate::new(200).set_body_json(tool_call_response())
            } else {
                assert_eq!(
                    body.get("previous_response_id").and_then(|v| v.as_str()),
                    Some("resp_tool")
                );
                let input = body.get("input").or_fail_with("tool round input");
                assert!(input.is_array());
                ResponseTemplate::new(200).set_body_json(final_after_tool())
            }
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
        "use echo",
        &opts(server.uri()),
    )
    .await
    .or_fail();

    assert_eq!(out.content.as_deref(), Some("done"));
    assert_eq!(out.rounds, 2);
}

#[tokio::test]
async fn responses_stream_text_deltas() {
    let server = MockServer::start().await;
    let mut body = String::new();
    body.push_str(&format!(
        "data: {}\n\n",
        json!({
            "type": "response.created",
            "response": { "id": "resp_stream" }
        })
    ));
    for token in ["Hi", " there"] {
        body.push_str(&format!(
            "data: {}\n\n",
            json!({
                "type": "response.output_text.delta",
                "delta": token
            })
        ));
    }
    body.push_str(&format!(
        "data: {}\n\n",
        json!({
            "type": "response.completed",
            "response": {
                "id": "resp_stream",
                "usage": { "input_tokens": 1, "output_tokens": 2, "total_tokens": 3 }
            }
        })
    ));

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"))
        .mount(&server)
        .await;

    let mut deltas = Vec::new();
    let out = stream_response(
        &http_client(),
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        "hi",
        &opts(server.uri()),
        |d| deltas.push(d),
    )
    .await
    .or_fail();

    assert_eq!(deltas, ["Hi", " there"]);
    assert_eq!(out.content, "Hi there");
    assert_eq!(out.id, "resp_stream");
}

fn volatile_opts(base_url: String) -> ChatOptions {
    ChatOptions {
        system_prompt_blocks: Some(vec![SystemPromptBlock::cached("base")]),
        volatile_suffix_blocks: Some(vec![SystemPromptBlock::uncached("persona")]),
        ..opts(base_url)
    }
}

async fn assert_turn_context_sent(server: &MockServer) {
    let requests = server.received_requests().await.or_fail_with("requests");
    assert!(!requests.is_empty());
    for request in requests {
        let body: serde_json::Value =
            serde_json::from_slice(&request.body).or_fail_with("json body");
        assert_eq!(body["instructions"], "base");
        let content = match body["input"].as_array() {
            Some(input) => {
                assert_eq!(input.len(), 1);
                assert_eq!(input[0]["role"], "user");
                &input[0]["content"]
            }
            None => &body["input"],
        };
        assert_eq!(content, "<turn_context>\npersona\n</turn_context>\n\nhi");
    }
}

#[tokio::test]
async fn responses_complete_leads_user_input_with_turn_context() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(text_response("ok")))
        .mount(&server)
        .await;

    complete_with_tools(
        &http_client(),
        &ToolRegistry::new(),
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        "hi",
        &volatile_opts(server.uri()),
    )
    .await
    .or_fail();

    assert_turn_context_sent(&server).await;
}

#[tokio::test]
async fn responses_streams_lead_user_input_with_turn_context() {
    let server = MockServer::start().await;
    let sse = format!(
        "data: {}\n\ndata: {}\n\n",
        json!({ "type": "response.output_text.delta", "delta": "ok" }),
        json!({ "type": "response.completed", "response": { "id": "resp_stream" } }),
    );
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
        .mount(&server)
        .await;

    let options = volatile_opts(server.uri());
    stream_response(
        &http_client(),
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        "hi",
        &options,
        |_| {},
    )
    .await
    .or_fail();
    stream_complete_with_tools(
        &http_client(),
        &ToolRegistry::new(),
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "hi")],
        &options,
        StreamCallbacks::new(|_| {}, |_| {}),
    )
    .await
    .or_fail();

    assert_eq!(
        server
            .received_requests()
            .await
            .or_fail_with("requests")
            .len(),
        2
    );
    assert_turn_context_sent(&server).await;
}

#[tokio::test]
async fn responses_answer_after_tool_cap_closes_without_tools() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(|req: &wiremock::Request| {
            let body: serde_json::Value = serde_json::from_slice(&req.body).or_fail();
            let reply = if body.get("tools").is_some() {
                tool_call_response()
            } else {
                final_after_tool()
            };
            ResponseTemplate::new(200).set_body_json(reply)
        })
        .mount(&server)
        .await;

    let reg = ToolRegistry::new();
    reg.register(Arc::new(EchoTool)).await.or_fail();
    let options = ChatOptions {
        max_tool_rounds: 1,
        answer_after_tool_cap: true,
        ..opts(server.uri())
    };

    let out = complete_with_tools(
        &http_client(),
        &reg,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        "use echo",
        &options,
    )
    .await
    .or_fail();

    assert_eq!(out.content.as_deref(), Some("done"));
    assert_eq!(out.rounds, 2);
}

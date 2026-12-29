use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::sync::Mutex;

use super::{DispatchCtx, dispatch_one, new_tool_loop_guard};
use crate::events::{CollectingSubscriber, ProcessEventKind, StatusEmitter};
use crate::fixture::Fixture as _;
use crate::hooks::HookRegistry;
use crate::openai::{FunctionCall, ToolCall};
use crate::tools::{Tool, ToolInvokeError, ToolRegistry, ToolSpec};

struct CountingRead {
    calls: AtomicU32,
    content: Arc<Mutex<String>>,
}

#[async_trait]
impl Tool for CountingRead {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new("read", json!({"type": "object"}))
    }

    async fn call(&self, _arguments: Value) -> Result<Value, ToolInvokeError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let content = self.content.lock().await.clone();
        Ok(json!({ "ok": true, "content": content }))
    }
}

struct CountingEdit {
    calls: AtomicU32,
    content: Arc<Mutex<String>>,
}

#[async_trait]
impl Tool for CountingEdit {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new("edit", json!({"type": "object"}))
    }

    async fn call(&self, arguments: Value) -> Result<Value, ToolInvokeError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let new_string = arguments
            .get("new_string")
            .and_then(Value::as_str)
            .unwrap_or("edited")
            .to_string();
        *self.content.lock().await = new_string.clone();
        Ok(json!({ "ok": true, "rel_path": "src/foo.rs" }))
    }
}

fn tool_call(id: &str, name: &str, args: Value) -> ToolCall {
    ToolCall {
        id: id.into(),
        kind: "function".into(),
        function: FunctionCall {
            name: name.into(),
            arguments: args.to_string(),
        },
    }
}

#[tokio::test]
async fn read_edit_read_invokes_read_twice_and_returns_post_edit_state() {
    let content = Arc::new(Mutex::new("before".to_string()));
    let read = Arc::new(CountingRead {
        calls: AtomicU32::new(0),
        content: Arc::clone(&content),
    });
    let edit = Arc::new(CountingEdit {
        calls: AtomicU32::new(0),
        content: Arc::clone(&content),
    });
    let registry = ToolRegistry::new();
    registry
        .register(read.clone())
        .await
        .or_fail_with("register read");
    registry
        .register(edit.clone())
        .await
        .or_fail_with("register edit");
    let hooks = HookRegistry::new();
    let loop_guard = new_tool_loop_guard();
    let ctx = DispatchCtx {
        hooks: &hooks,
        registry: &registry,
        status_emitter: None,
        request_id: "req",
        round: 1,
        model: "test",
        emit_start: false,
        tool_result_max_chars: 0,
        loop_guard: Some(&loop_guard),
        cancel: None,
        code_allowlist: None,
        code_limits: Default::default(),
    };

    let first_read = dispatch_one(
        &tool_call("1", "read", json!({"path": "src/foo.rs"})),
        ctx.clone(),
    )
    .await
    .or_fail_with("first read");
    let first_text = first_read
        .content
        .as_ref()
        .and_then(|content| content.as_text())
        .or_fail_with("first read text");
    assert!(first_text.contains("before"));

    dispatch_one(
        &tool_call(
            "2",
            "edit",
            json!({
                "path": "src/foo.rs",
                "old_string": "before",
                "new_string": "after"
            }),
        ),
        ctx.clone(),
    )
    .await
    .or_fail_with("edit");

    let second_read = dispatch_one(&tool_call("3", "read", json!({"path": "src/foo.rs"})), ctx)
        .await
        .or_fail_with("second read");
    let second_text = second_read
        .content
        .as_ref()
        .and_then(|content| content.as_text())
        .or_fail_with("second read text");
    assert!(
        second_text.contains("after"),
        "second read must return post-edit state, got {second_text}"
    );
    assert!(!second_text.contains("before"));
    assert_eq!(read.calls.load(Ordering::SeqCst), 2);
    assert_eq!(edit.calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn tool_call_start_event_includes_arguments() {
    let read = Arc::new(CountingRead {
        calls: AtomicU32::new(0),
        content: Arc::new(Mutex::new("body".to_string())),
    });
    let registry = ToolRegistry::new();
    registry.register(read).await.or_fail_with("register read");
    let hooks = HookRegistry::new();
    let emitter = Arc::new(StatusEmitter::new());
    let collector = Arc::new(CollectingSubscriber::new());
    emitter.subscribe(collector.clone()).await;
    let ctx = DispatchCtx {
        hooks: &hooks,
        registry: &registry,
        status_emitter: Some(&emitter),
        request_id: "req",
        round: 1,
        model: "test",
        emit_start: true,
        tool_result_max_chars: 0,
        loop_guard: None,
        cancel: None,
        code_allowlist: None,
        code_limits: Default::default(),
    };
    let args = json!({"path": "src/foo.rs"}).to_string();
    dispatch_one(&tool_call("1", "read", json!({"path": "src/foo.rs"})), ctx)
        .await
        .or_fail_with("read");
    let events = collector.take_events().await;
    let start = events
        .iter()
        .find(|event| event.kind == ProcessEventKind::ToolCallStart)
        .or_fail_with("tool start");
    assert_eq!(
        start.metadata.get("arguments").map(String::as_str),
        Some(args.as_str())
    );
    let end = events
        .iter()
        .find(|event| event.kind == ProcessEventKind::ToolCallEnd)
        .or_fail_with("tool end");
    assert!(
        end.metadata
            .get("result")
            .is_some_and(|result| result.contains("body"))
    );
}

#[test]
fn chat_rejects_an_embedding_model_reference() {
    let model_ref = crate::providers::parse_model_ref("openai:embedding:text-embedding-3-small");
    let Err(error) =
        super::resolve_chat_provider(&model_ref, &crate::providers::ProviderCredentials::new())
    else {
        panic!("embedding model must not resolve as chat");
    };
    assert!(matches!(
        error,
        super::ChatError::UnsupportedModelCapability(crate::providers::ModelCapability::Embedding)
    ));
}

#[tokio::test]
async fn gateway_streams_anthropic_via_openai_sse_in_tool_loop() {
    use std::sync::Arc;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use crate::guardrails::GuardrailRegistry;
    use crate::hooks::HookRegistry;
    use crate::http::{ClientConfig, HttpClient};
    use crate::openai::ChatMessage;
    use crate::providers::ProviderCredentials;
    use crate::tools::ToolRegistry;

    use super::StreamCallbacks;

    let server = MockServer::start().await;
    let sse = concat!(
        "data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello from gateway\"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(header("authorization", "Bearer sgw-test"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse),
        )
        .expect(1)
        .mount(&server)
        .await;

    let mut creds = ProviderCredentials::new();
    creds.set_gateway(server.uri(), "sgw-test");
    let mut options = super::ChatOptions::new("", "", "anthropic:claude-sonnet-4-5");
    options.provider_credentials = Some(Arc::new(creds));

    let http = HttpClient::new(ClientConfig::default()).or_fail_with("http");
    let tools = ToolRegistry::new();
    let hooks = HookRegistry::new();
    let guardrails = GuardrailRegistry::new();
    let mut chunks = String::new();

    let outcome = super::stream_complete_with_tools(
        &http,
        &tools,
        &hooks,
        &guardrails,
        vec![ChatMessage::text("user", "hi")],
        &options,
        StreamCallbacks::new(|delta: String| chunks.push_str(&delta), |_| {}),
    )
    .await
    .or_fail_with("gateway anthropic stream");

    assert_eq!(outcome.content, "hello from gateway");
    assert_eq!(chunks, "hello from gateway");
}

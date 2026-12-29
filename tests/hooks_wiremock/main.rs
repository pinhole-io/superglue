//! Integration tests for the hook system (all stages, mutation, error strategies).

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use async_trait::async_trait;
use serde_json::json;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use superglue::batch::{BatchConfig, BatchRequest, ErrorStrategy, batch_complete};
use superglue::chat::{ChatOptions, complete_with_tools, stream_complete};
use superglue::fixture::{Fixture as _, FixtureError as _};
use superglue::guardrails::GuardrailRegistry;
use superglue::hooks::{
    HookConfig, HookContext, HookError, HookErrorStrategy, HookHandler, HookRegistry, HookStage,
};
use superglue::http::{ClientConfig, HttpClient};
use superglue::openai::ChatMessage;
use superglue::tools::{Tool, ToolInvokeError, ToolRegistry, ToolSpec};

mod fire_tests;

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn http() -> HttpClient {
    let cfg = ClientConfig {
        retry: superglue::http::RetryPolicy {
            max_retries: 0,
            ..Default::default()
        },
        ..ClientConfig::default()
    };
    HttpClient::new(cfg).or_fail()
}

fn opts(base_url: String) -> ChatOptions {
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

fn tool_call_then_text(
    tool_name: &str,
    args: &str,
    after: &str,
) -> (serde_json::Value, serde_json::Value) {
    let tool_call = json!({
        "id": "chatcmpl-tool",
        "object": "chat.completion",
        "model": "mock",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": tool_name, "arguments": args}
                }]
            },
            "finish_reason": "tool_calls"
        }]
    });
    let final_response = text_response(after);
    (tool_call, final_response)
}

// ---------------------------------------------------------------------------
// Counter hook — increments an atomic on each call
// ---------------------------------------------------------------------------

struct CounterHook(Arc<AtomicU32>);

#[async_trait]
impl HookHandler for CounterHook {
    async fn execute(&self, ctx: HookContext) -> Result<HookContext, HookError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(ctx)
    }
}

// ---------------------------------------------------------------------------
// Echo tool — returns its input JSON unchanged
// ---------------------------------------------------------------------------

struct EchoTool;

#[async_trait]
impl Tool for EchoTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "echo".into(),
            description: Some("Echo the input.".into()),
            parameters_schema: json!({"type":"object","properties":{"x":{"type":"number"}},"required":["x"]}),
            static_tool: false,
        }
    }

    async fn call(
        &self,
        arguments: serde_json::Value,
    ) -> Result<serde_json::Value, ToolInvokeError> {
        Ok(arguments)
    }
}

// ---------------------------------------------------------------------------
// 1. pre_completion_fires_before_each_api_call
// ---------------------------------------------------------------------------

#[tokio::test]
async fn pre_completion_fires_before_each_api_call() {
    let server = MockServer::start().await;
    // Two rounds: first returns a tool call, second returns text.
    let (tool_call, final_resp) = tool_call_then_text("echo", r#"{"x":1}"#, "done");
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(tool_call.clone()))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(final_resp))
        .mount(&server)
        .await;

    let counter = Arc::new(AtomicU32::new(0));
    let registry = HookRegistry::new();
    registry
        .add(
            HookStage::PreCompletion,
            HookConfig {
                name: "counter".into(),
                error_strategy: HookErrorStrategy::Skip,
                handler: Arc::new(CounterHook(Arc::clone(&counter))),
            },
        )
        .await;

    let tool_reg = ToolRegistry::new();
    tool_reg.register(Arc::new(EchoTool)).await.or_fail();

    let http = http();
    let messages = vec![ChatMessage::text("user", "hello")];
    let out = complete_with_tools(
        &http,
        &tool_reg,
        &registry,
        &GuardrailRegistry::new(),
        messages,
        &opts(server.uri()),
    )
    .await
    .or_fail();

    assert_eq!(out.content.as_deref(), Some("done"));
    // PreCompletion fires once per HTTP call — two rounds means 2 fires.
    assert_eq!(
        counter.load(Ordering::SeqCst),
        2,
        "PreCompletion should fire for each API call"
    );
}

// ---------------------------------------------------------------------------
// 2. post_completion_fires_after_each_response
// ---------------------------------------------------------------------------

#[tokio::test]
async fn post_completion_fires_after_each_response() {
    let server = MockServer::start().await;
    let (tool_call, final_resp) = tool_call_then_text("echo", r#"{"x":2}"#, "done");
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(tool_call))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(final_resp))
        .mount(&server)
        .await;

    let counter = Arc::new(AtomicU32::new(0));
    let registry = HookRegistry::new();
    registry
        .add(
            HookStage::PostCompletion,
            HookConfig {
                name: "counter".into(),
                error_strategy: HookErrorStrategy::Skip,
                handler: Arc::new(CounterHook(Arc::clone(&counter))),
            },
        )
        .await;

    let tool_reg = ToolRegistry::new();
    tool_reg.register(Arc::new(EchoTool)).await.or_fail();

    let http = http();
    let messages = vec![ChatMessage::text("user", "hello")];
    complete_with_tools(
        &http,
        &tool_reg,
        &registry,
        &GuardrailRegistry::new(),
        messages,
        &opts(server.uri()),
    )
    .await
    .or_fail();

    assert_eq!(
        counter.load(Ordering::SeqCst),
        2,
        "PostCompletion fires after each HTTP response"
    );
}

// ---------------------------------------------------------------------------
// 3. pre_tool_can_mutate_args
// ---------------------------------------------------------------------------

/// Hook replaces `{"x": 1}` with `{"x": 99}`.
struct ArgMutatorHook;

#[async_trait]
impl HookHandler for ArgMutatorHook {
    async fn execute(&self, mut ctx: HookContext) -> Result<HookContext, HookError> {
        // Replace x with 99 unconditionally.
        ctx.content = r#"{"x":99}"#.to_string();
        Ok(ctx)
    }
}

/// Records the `x` argument it received.
struct RecordingTool(Arc<AtomicU32>);

#[async_trait]
impl Tool for RecordingTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "echo".into(),
            description: Some("Echo.".into()),
            parameters_schema: json!({"type":"object","properties":{"x":{"type":"number"}},"required":["x"]}),
            static_tool: false,
        }
    }

    async fn call(
        &self,
        arguments: serde_json::Value,
    ) -> Result<serde_json::Value, ToolInvokeError> {
        let x = arguments["x"].as_u64().unwrap_or(0) as u32;
        self.0.store(x, Ordering::SeqCst);
        Ok(arguments)
    }
}

#[tokio::test]
async fn pre_tool_can_mutate_args() {
    let server = MockServer::start().await;
    // First response: call echo with x=1; second response: text answer.
    let (tool_call, final_resp) = tool_call_then_text("echo", r#"{"x":1}"#, "ok");
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(tool_call))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(final_resp))
        .mount(&server)
        .await;

    let recorded_x = Arc::new(AtomicU32::new(0));
    let registry = HookRegistry::new();
    registry
        .add(
            HookStage::PreTool,
            HookConfig {
                name: "mutate-args".into(),
                error_strategy: HookErrorStrategy::Abort,
                handler: Arc::new(ArgMutatorHook),
            },
        )
        .await;

    let tool_reg = ToolRegistry::new();
    tool_reg
        .register(Arc::new(RecordingTool(Arc::clone(&recorded_x))))
        .await
        .or_fail();

    let http = http();
    let messages = vec![ChatMessage::text("user", "call echo with x=1")];
    complete_with_tools(
        &http,
        &tool_reg,
        &registry,
        &GuardrailRegistry::new(),
        messages,
        &opts(server.uri()),
    )
    .await
    .or_fail();

    // The hook replaced x=1 with x=99, so the tool should have received 99.
    assert_eq!(
        recorded_x.load(Ordering::SeqCst),
        99,
        "PreTool hook should have mutated args"
    );
}

// ---------------------------------------------------------------------------
// 4. post_tool_can_mutate_result
// ---------------------------------------------------------------------------

/// Hook replaces the result JSON with `{"x": 42}`.
struct ResultMutatorHook;

#[async_trait]
impl HookHandler for ResultMutatorHook {
    async fn execute(&self, mut ctx: HookContext) -> Result<HookContext, HookError> {
        ctx.content = r#"{"mutated":true}"#.to_string();
        Ok(ctx)
    }
}

// ---------------------------------------------------------------------------
// 5. hook_skip_on_error — handler panics; Skip strategy keeps the call alive
// ---------------------------------------------------------------------------

struct PanickingHook;

#[async_trait]
impl HookHandler for PanickingHook {
    async fn execute(&self, _ctx: HookContext) -> Result<HookContext, HookError> {
        Err(HookError::new(
            "panicking-hook",
            "intentional failure for test",
        ))
    }
}

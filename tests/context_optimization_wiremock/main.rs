//! Dynamic tool routing and context condensing (GlueLLM parity).

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use async_trait::async_trait;
use serde_json::json;
use superglue::chat::{ChatOptions, complete_with_tools};
use superglue::context::SummarizeContextConfig;
use superglue::events::{ProcessEventKind, StatusEmitter, StatusSubscriber};
use superglue::fixture::{Fixture as _, FixtureError as _};
use superglue::guardrails::GuardrailRegistry;
use superglue::hooks::HookRegistry;
use superglue::http::{ClientConfig, HttpClient};
use superglue::openai::ChatMessage;
use superglue::tools::{CODE_TOOL_NAME, ROUTER_TOOL_NAME, Tool, ToolMode, ToolRegistry, ToolSpec};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

mod call_tests;
mod keep_tests;
mod mode_code_tests;
mod mode_tests;

struct WeatherTool;

#[async_trait]
impl Tool for WeatherTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "get_weather".into(),
            description: Some("Get weather for a city".into()),
            parameters_schema: json!({"type":"object","properties":{"city":{"type":"string"}}}),
            static_tool: false,
        }
    }

    async fn call(
        &self,
        args: serde_json::Value,
    ) -> Result<serde_json::Value, superglue::tools::ToolInvokeError> {
        Ok(json!({"city": args["city"], "temp": 72}))
    }
}

struct CalcTool;

#[async_trait]
impl Tool for CalcTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "calculate".into(),
            description: Some("Evaluate math".into()),
            parameters_schema: json!({"type":"object"}),
            static_tool: false,
        }
    }

    async fn call(
        &self,
        _args: serde_json::Value,
    ) -> Result<serde_json::Value, superglue::tools::ToolInvokeError> {
        Ok(json!({"result": 4}))
    }
}

struct PinnedTool;

#[async_trait]
impl Tool for PinnedTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "get_time".into(),
            description: Some("Current UTC time".into()),
            parameters_schema: json!({"type":"object"}),
            static_tool: true,
        }
    }

    async fn call(
        &self,
        _args: serde_json::Value,
    ) -> Result<serde_json::Value, superglue::tools::ToolInvokeError> {
        Ok(json!({"time": "12:00Z"}))
    }
}

fn router_call_response() -> serde_json::Value {
    json!({
        "model": "mock",
        "choices": [{
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_router",
                    "type": "function",
                    "function": {
                        "name": ROUTER_TOOL_NAME,
                        "arguments": "{\"query\":\"weather in Paris\"}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    })
}

fn route_resolve_response() -> serde_json::Value {
    json!({
        "model": "mock",
        "choices": [{
            "message": {
                "role": "assistant",
                "content": "[\"get_weather\"]"
            },
            "finish_reason": "stop"
        }]
    })
}

fn weather_tool_call_response() -> serde_json::Value {
    json!({
        "model": "mock",
        "choices": [{
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_w",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": "{\"city\":\"Paris\"}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    })
}

fn code_tool_call_response() -> serde_json::Value {
    json!({
        "model": "mock",
        "choices": [{
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_code",
                    "type": "function",
                    "function": {
                        "name": CODE_TOOL_NAME,
                        "arguments": "{\"source\":\"const w = await tools.get_weather({city:\\\"Paris\\\"}); return {temp: w.temp};\"}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    })
}

fn code_missing_source_response() -> serde_json::Value {
    json!({
        "model": "mock",
        "choices": [{
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_code_missing_source",
                    "type": "function",
                    "function": {
                        "name": CODE_TOOL_NAME,
                        "arguments": "{}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    })
}

fn final_text_response() -> serde_json::Value {
    json!({
        "model": "mock",
        "choices": [{
            "message": {"role": "assistant", "content": "It is 72F in Paris."},
            "finish_reason": "stop"
        }]
    })
}

struct EventCollector {
    events: Arc<tokio::sync::Mutex<Vec<superglue::events::ProcessEvent>>>,
}

#[async_trait]
impl StatusSubscriber for EventCollector {
    async fn on_event(&self, event: superglue::events::ProcessEvent) {
        self.events.lock().await.push(event);
    }
}

#[tokio::test]
async fn dynamic_routing_selects_tools_then_executes() {
    let server = MockServer::start().await;
    let n = Arc::new(AtomicU32::new(0));
    let n2 = Arc::clone(&n);
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |_req: &wiremock::Request| {
            let i = n2.fetch_add(1, Ordering::SeqCst);
            let body = match i {
                0 => router_call_response(),
                1 => route_resolve_response(),
                2 => weather_tool_call_response(),
                _ => final_text_response(),
            };
            ResponseTemplate::new(200).set_body_json(body)
        })
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new();
    reg.register(Arc::new(WeatherTool)).await.or_fail();
    reg.register(Arc::new(CalcTool)).await.or_fail();
    reg.register(Arc::new(PinnedTool)).await.or_fail();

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
        max_tool_rounds: 8,
        tool_mode: ToolMode::Dynamic,
        tool_route_model: Some("mock".into()),
        status_emitter: Some(Arc::new(emitter)),
        ..Default::default()
    };

    let out = complete_with_tools(
        &http,
        &reg,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "What's the weather in Paris?")],
        &opts,
    )
    .await
    .or_fail();

    assert_eq!(out.content.as_deref(), Some("It is 72F in Paris."));
    let evs = events.lock().await;
    assert!(evs.iter().any(|e| e.kind == ProcessEventKind::ToolRoute));
}

struct FlakyTool {
    attempts: Arc<AtomicU32>,
}

#[async_trait]
impl Tool for FlakyTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "flaky".into(),
            description: Some("Fails once then succeeds".into()),
            parameters_schema: json!({"type": "object"}),
            static_tool: false,
        }
    }

    async fn call(
        &self,
        _args: serde_json::Value,
    ) -> Result<serde_json::Value, superglue::tools::ToolInvokeError> {
        let attempt = self.attempts.fetch_add(1, Ordering::SeqCst);
        if attempt == 0 {
            Err(superglue::tools::ToolInvokeError::handler(
                "transient failure",
                Some("transient".into()),
            ))
        } else {
            Ok(json!({"ok": true, "attempt": attempt + 1}))
        }
    }
}

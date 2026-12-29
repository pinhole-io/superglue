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

#[tokio::test]
async fn code_mode_returns_catalog_then_runs_javascript() {
    let server = MockServer::start().await;
    let n = Arc::new(AtomicU32::new(0));
    let n2 = Arc::clone(&n);
    let seen_tools = Arc::new(tokio::sync::Mutex::new(Vec::<Vec<String>>::new()));
    let seen_tools2 = Arc::clone(&seen_tools);
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |req: &wiremock::Request| {
            if let Ok(body) = serde_json::from_slice::<serde_json::Value>(&req.body) {
                let names = body
                    .get("tools")
                    .and_then(|t| t.as_array())
                    .map(|tools| {
                        tools
                            .iter()
                            .filter_map(|t| {
                                t.pointer("/function/name")
                                    .or_else(|| t.get("name"))
                                    .and_then(|n| n.as_str())
                                    .map(str::to_string)
                            })
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                if let Ok(mut guard) = seen_tools2.try_lock() {
                    guard.push(names);
                }
            }
            let i = n2.fetch_add(1, Ordering::SeqCst);
            let body = match i {
                0 => router_call_response(),
                1 => route_resolve_response(),
                2 => code_tool_call_response(),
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

    let opts = ChatOptions {
        base_url: server.uri(),
        api_key: secrecy::SecretString::from("sk-test".to_string()),
        model: "mock".into(),
        max_tool_rounds: 8,
        tool_mode: ToolMode::Code,
        tool_route_model: Some("mock".into()),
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

    let catalog = out
        .messages
        .iter()
        .find(|m| m.role == "tool" && m.name.as_deref() == Some(ROUTER_TOOL_NAME));
    let catalog_text = catalog
        .and_then(|m| m.content.as_ref())
        .and_then(|c| c.as_text())
        .or_fail_with("request_tools catalog");
    let catalog_json: serde_json::Value = serde_json::from_str(catalog_text).or_fail();
    assert_eq!(catalog_json["tools"][0]["name"], "get_weather");
    assert!(catalog_json["tools"][0]["parameters"].is_object());
    assert_eq!(catalog_json["static_tools"][0]["name"], "get_time");

    let code_result = out
        .messages
        .iter()
        .find(|m| m.role == "tool" && m.name.as_deref() == Some(CODE_TOOL_NAME));
    let code_text = code_result
        .and_then(|m| m.content.as_ref())
        .and_then(|c| c.as_text())
        .or_fail_with("code result");
    let code_json: serde_json::Value = serde_json::from_str(code_text).or_fail();
    assert_eq!(code_json["ok"], true);
    assert_eq!(code_json["result"]["temp"], 72);

    let seen = seen_tools.lock().await;
    let after_route = seen
        .iter()
        .find(|names| names.iter().any(|n| n == CODE_TOOL_NAME))
        .or_fail_with("LLM request that exposed code");
    assert!(after_route.iter().any(|n| n == CODE_TOOL_NAME));
    assert!(after_route.iter().any(|n| n == "get_time"));
    assert!(!after_route.iter().any(|n| n == "get_weather"));
    assert!(!after_route.iter().any(|n| n == "calculate"));
}

#[tokio::test]
async fn code_mode_missing_source_returns_soft_tool_error() {
    let server = MockServer::start().await;
    let n = Arc::new(AtomicU32::new(0));
    let n2 = Arc::clone(&n);
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |_req: &wiremock::Request| {
            let body = match n2.fetch_add(1, Ordering::SeqCst) {
                0 => router_call_response(),
                1 => route_resolve_response(),
                2 => code_missing_source_response(),
                _ => final_text_response(),
            };
            ResponseTemplate::new(200).set_body_json(body)
        })
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new();
    reg.register(Arc::new(WeatherTool)).await.or_fail();
    reg.register(Arc::new(PinnedTool)).await.or_fail();
    let opts = ChatOptions {
        base_url: server.uri(),
        api_key: secrecy::SecretString::from("sk-test".to_string()),
        model: "mock".into(),
        max_tool_rounds: 4,
        tool_mode: ToolMode::Code,
        tool_route_model: Some("mock".into()),
        ..Default::default()
    };

    let out = complete_with_tools(
        &http,
        &reg,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "Use code mode.")],
        &opts,
    )
    .await
    .or_fail();

    assert_eq!(out.content.as_deref(), Some("It is 72F in Paris."));
    let code_result = out
        .messages
        .iter()
        .find(|m| m.role == "tool" && m.name.as_deref() == Some(CODE_TOOL_NAME))
        .and_then(|m| m.content.as_ref())
        .and_then(|content| content.as_text())
        .or_fail_with("soft code error result");
    let code_json: serde_json::Value = serde_json::from_str(code_result).or_fail();
    assert_eq!(code_json["ok"], false);
    assert!(
        code_json["error"]
            .as_str()
            .or_fail()
            .contains("non-empty `source`")
    );
}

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

#[tokio::test]
async fn code_mode_nested_hooks_retry_and_events_run() {
    use superglue::hooks::{
        HookConfig, HookContext, HookError, HookErrorStrategy, HookHandler, HookStage,
    };

    struct BlockCalcPreTool {
        seen_nested: Arc<tokio::sync::Mutex<Vec<String>>>,
    }

    #[async_trait]
    impl HookHandler for BlockCalcPreTool {
        async fn execute(&self, mut ctx: HookContext) -> Result<HookContext, HookError> {
            let tool_name = ctx
                .metadata
                .get("tool_name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if ctx.metadata.get("nested_in_code").and_then(|v| v.as_bool()) == Some(true) {
                self.seen_nested.lock().await.push(tool_name.clone());
            }
            if tool_name == "calculate" {
                ctx.metadata.insert("tool_skip".into(), json!(true));
                ctx.metadata.insert(
                    "tool_skip_result".into(),
                    json!(r#"{"ok":false,"error":"blocked by policy"}"#),
                );
            }
            Ok(ctx)
        }
    }

    struct TagPostTool {
        seen_tools: Arc<tokio::sync::Mutex<Vec<String>>>,
    }

    #[async_trait]
    impl HookHandler for TagPostTool {
        async fn execute(&self, mut ctx: HookContext) -> Result<HookContext, HookError> {
            let tool_name = ctx
                .metadata
                .get("tool_name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            self.seen_tools.lock().await.push(tool_name.clone());
            if tool_name == "get_weather"
                && let Ok(mut val) = serde_json::from_str::<serde_json::Value>(&ctx.content)
                && let Some(obj) = val.as_object_mut()
            {
                obj.insert("hooked".into(), json!(true));
                ctx.content = serde_json::to_string(&val).or_fail();
            }
            Ok(ctx)
        }
    }

    let server = MockServer::start().await;
    let n = Arc::new(AtomicU32::new(0));
    let n2 = Arc::clone(&n);
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |_req: &wiremock::Request| {
            let body = match n2.fetch_add(1, Ordering::SeqCst) {
                0 => router_call_response(),
                1 => json!({
                    "model": "mock",
                    "choices": [{
                        "message": { "role": "assistant", "content": "[\"get_weather\",\"calculate\",\"flaky\"]" },
                        "finish_reason": "stop"
                    }]
                }),
                2 => json!({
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
                                    "arguments": serde_json::to_string(&json!({
                                        "source": "const w = await tools.get_weather({city:\"Paris\"}); const f = await tools.flaky({}); let blocked = null; try { await tools.calculate({}); } catch (e) { blocked = String(e); } return { w, f, blocked };"
                                    })).or_fail()
                                }
                            }]
                        },
                        "finish_reason": "tool_calls"
                    }]
                }),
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
    let attempts = Arc::new(AtomicU32::new(0));
    reg.register_with_policy(
        Arc::new(FlakyTool {
            attempts: Arc::clone(&attempts),
        }),
        superglue::tools::ToolRetryPolicy {
            on_error: superglue::tools::OnToolError::Retry {
                max: 2,
                initial_delay_ms: 1,
            },
        },
    )
    .await
    .or_fail();

    let hooks = HookRegistry::new();
    let seen_nested = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    hooks
        .add(
            HookStage::PreTool,
            HookConfig {
                name: "block_calc".into(),
                error_strategy: HookErrorStrategy::Abort,
                handler: Arc::new(BlockCalcPreTool {
                    seen_nested: Arc::clone(&seen_nested),
                }),
            },
        )
        .await;
    let seen_post = Arc::new(tokio::sync::Mutex::new(Vec::new()));
    hooks
        .add(
            HookStage::PostTool,
            HookConfig {
                name: "tag_post".into(),
                error_strategy: HookErrorStrategy::Abort,
                handler: Arc::new(TagPostTool {
                    seen_tools: Arc::clone(&seen_post),
                }),
            },
        )
        .await;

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
        max_tool_rounds: 6,
        tool_mode: ToolMode::Code,
        tool_route_model: Some("mock".into()),
        status_emitter: Some(Arc::new(emitter)),
        ..Default::default()
    };

    let out = complete_with_tools(
        &http,
        &reg,
        &hooks,
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "Run nested tools")],
        &opts,
    )
    .await
    .or_fail();

    let code_msg = out
        .messages
        .iter()
        .find(|m| m.role == "tool" && m.name.as_deref() == Some(CODE_TOOL_NAME))
        .and_then(|m| m.content.as_ref())
        .and_then(|c| c.as_text())
        .or_fail();
    let code_json: serde_json::Value = serde_json::from_str(code_msg).or_fail();
    assert_eq!(code_json["ok"], true);
    assert_eq!(code_json["result"]["w"]["hooked"], true);
    assert_eq!(code_json["result"]["f"]["attempt"], 2);
    assert!(
        code_json["result"]["blocked"]
            .as_str()
            .or_fail()
            .contains("blocked by policy")
    );
    assert_eq!(attempts.load(Ordering::SeqCst), 2);

    let nested = seen_nested.lock().await;
    assert_eq!(nested.len(), 3);
    let post = seen_post.lock().await;
    assert!(post.contains(&"get_weather".to_string()));
    assert!(post.contains(&"flaky".to_string()));
    assert!(post.contains(&CODE_TOOL_NAME.to_string()));

    let evs = events.lock().await;
    let nested_starts: Vec<_> = evs
        .iter()
        .filter(|e| {
            e.kind == ProcessEventKind::ToolCallStart
                && e.metadata.get("nested_in_code").map(String::as_str) == Some("true")
        })
        .collect();
    assert_eq!(nested_starts.len(), 3);
    assert!(
        nested_starts.iter().all(
            |e| e.metadata.get("parent_tool_call_id").map(String::as_str) == Some("call_code")
        )
    );
}

#[tokio::test]
async fn code_mode_nested_pretool_abort_cannot_be_caught_by_js() {
    use superglue::hooks::{
        HookConfig, HookContext, HookError, HookErrorStrategy, HookHandler, HookStage,
    };

    struct AbortOnWeather;

    #[async_trait]
    impl HookHandler for AbortOnWeather {
        async fn execute(&self, ctx: HookContext) -> Result<HookContext, HookError> {
            if ctx.metadata.get("tool_name").and_then(|v| v.as_str()) == Some("get_weather") {
                return Err(HookError::new("security_gate", "forbidden tool"));
            }
            Ok(ctx)
        }
    }

    let server = MockServer::start().await;
    let n = Arc::new(AtomicU32::new(0));
    let n2 = Arc::clone(&n);
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |_req: &wiremock::Request| {
            let body = match n2.fetch_add(1, Ordering::SeqCst) {
                0 => router_call_response(),
                1 => route_resolve_response(),
                _ => json!({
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
                                    "arguments": serde_json::to_string(&json!({
                                        "source": "try { await tools.get_weather({city:\"Paris\"}); } catch (e) { return {swallowed: String(e)}; } return {done: true};"
                                    })).or_fail()
                                }
                            }]
                        },
                        "finish_reason": "tool_calls"
                    }]
                }),
            };
            ResponseTemplate::new(200).set_body_json(body)
        })
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new();
    reg.register(Arc::new(WeatherTool)).await.or_fail();
    let hooks = HookRegistry::new();
    hooks
        .add(
            HookStage::PreTool,
            HookConfig {
                name: "security_gate".into(),
                error_strategy: HookErrorStrategy::Abort,
                handler: Arc::new(AbortOnWeather),
            },
        )
        .await;

    let opts = ChatOptions {
        base_url: server.uri(),
        api_key: secrecy::SecretString::from("sk-test".to_string()),
        model: "mock".into(),
        max_tool_rounds: 6,
        tool_mode: ToolMode::Code,
        tool_route_model: Some("mock".into()),
        ..Default::default()
    };

    let err = complete_with_tools(
        &http,
        &reg,
        &hooks,
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "Try to catch hook abort")],
        &opts,
    )
    .await
    .err_or_fail();

    assert!(
        matches!(err.root_cause(), superglue::chat::ChatError::Hook(_)),
        "expected ChatError::Hook, got {err:?}"
    );
}

#[tokio::test]
async fn stream_complete_with_tools_code_mode_does_not_early_dispatch_router() {
    use superglue::chat::{StreamCallbacks, stream_complete_with_tools};

    let server = MockServer::start().await;
    let n = Arc::new(AtomicU32::new(0));
    let n2 = Arc::clone(&n);
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |_req: &wiremock::Request| {
            let i = n2.fetch_add(1, Ordering::SeqCst);
            match i {
                0 => {
                    let sse = concat!(
                        "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"mock\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"call_router\",\"type\":\"function\",\"function\":{\"name\":\"request_tools\",\"arguments\":\"{\\\"query\\\":\\\"weather\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
                        "data: [DONE]\n\n"
                    );
                    ResponseTemplate::new(200)
                        .insert_header("content-type", "text/event-stream")
                        .set_body_string(sse)
                }
                1 => ResponseTemplate::new(200).set_body_json(route_resolve_response()),
                2 => {
                    let code_args = serde_json::to_string(&json!({
                        "source": "const w = await tools.get_weather({city:\"Paris\"}); return {temp: w.temp};"
                    }))
                    .or_fail();
                    let chunk = json!({
                        "id": "c2",
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": "mock",
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "tool_calls": [{
                                    "index": 0,
                                    "id": "call_code",
                                    "type": "function",
                                    "function": {
                                        "name": CODE_TOOL_NAME,
                                        "arguments": code_args
                                    }
                                }]
                            },
                            "finish_reason": "tool_calls"
                        }]
                    });
                    let sse = format!("data: {chunk}\n\ndata: [DONE]\n\n");
                    ResponseTemplate::new(200)
                        .insert_header("content-type", "text/event-stream")
                        .set_body_string(sse)
                }
                _ => {
                    let sse = concat!(
                        "data: {\"id\":\"c3\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"mock\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"72F\"},\"finish_reason\":\"stop\"}]}\n\n",
                        "data: [DONE]\n\n"
                    );
                    ResponseTemplate::new(200)
                        .insert_header("content-type", "text/event-stream")
                        .set_body_string(sse)
                }
            }
        })
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new();
    reg.register(Arc::new(WeatherTool)).await.or_fail();
    reg.register(Arc::new(CalcTool)).await.or_fail();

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
        max_tool_rounds: 6,
        tool_mode: ToolMode::Code,
        tool_route_model: Some("mock".into()),
        status_emitter: Some(Arc::new(emitter)),
        ..Default::default()
    };

    let mut streamed = String::new();
    let out = stream_complete_with_tools(
        &http,
        &reg,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "Weather in Paris?")],
        &opts,
        StreamCallbacks::new(|delta: String| streamed.push_str(&delta), |_| {}),
    )
    .await
    .or_fail();

    assert_eq!(streamed, "72F");
    assert_eq!(out.content, "72F");
    let evs = events.lock().await;
    assert!(evs.iter().any(|e| e.kind == ProcessEventKind::ToolRoute));
    assert!(!evs.iter().any(|e| {
        e.kind == ProcessEventKind::ToolCallStart
            && e.metadata.get("tool_name").map(String::as_str) == Some(ROUTER_TOOL_NAME)
    }));
}

#[tokio::test]
async fn responses_unary_and_streaming_support_code_and_dynamic_modes() {
    use superglue::chat::StreamCallbacks;

    let server = MockServer::start().await;
    let resp_n = Arc::new(AtomicU32::new(0));
    let resp_n2 = Arc::clone(&resp_n);
    let seen_tools = Arc::new(tokio::sync::Mutex::new(Vec::<Vec<String>>::new()));
    let seen_tools2 = Arc::clone(&seen_tools);

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(route_resolve_response()))
        .mount(&server)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(move |req: &wiremock::Request| {
            if let Ok(body) = serde_json::from_slice::<serde_json::Value>(&req.body) {
                let names = body
                    .get("tools")
                    .and_then(|t| t.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|t| t.get("name").and_then(|n| n.as_str()).map(str::to_string))
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                if let Ok(mut g) = seen_tools2.try_lock() {
                    g.push(names);
                }
            }
            let is_stream = serde_json::from_slice::<serde_json::Value>(&req.body)
                .ok()
                .and_then(|v| v.get("stream").and_then(|s| s.as_bool()))
                .unwrap_or(false);
            let i = resp_n2.fetch_add(1, Ordering::SeqCst);
            if is_stream {
                match i % 3 {
                    0 => {
                        let evs = [
                            json!({"type":"response.created","response":{"id":"r_stream_1"}}),
                            json!({"type":"response.function_call_arguments.done","call_id":"call_r","name":ROUTER_TOOL_NAME,"arguments":"{\"query\":\"weather\"}"}),
                            json!({"type":"response.completed","response":{"id":"r_stream_1","output":[{"type":"function_call","call_id":"call_r","name":ROUTER_TOOL_NAME,"arguments":"{\"query\":\"weather\"}"}]}}),
                        ];
                        let sse = evs.into_iter().map(|e| format!("data: {e}\n\n")).collect::<String>();
                        ResponseTemplate::new(200)
                            .insert_header("content-type", "text/event-stream")
                            .set_body_string(sse)
                    }
                    1 => {
                        let args = serde_json::to_string(&json!({
                            "source": "const w = await tools.get_weather({city:\"Paris\"}); return {temp: w.temp};"
                        }))
                        .or_fail();
                        let evs = [
                            json!({"type":"response.created","response":{"id":"r_stream_2"}}),
                            json!({"type":"response.function_call_arguments.done","call_id":"call_c","name":CODE_TOOL_NAME,"arguments":args}),
                            json!({"type":"response.completed","response":{"id":"r_stream_2","output":[{"type":"function_call","call_id":"call_c","name":CODE_TOOL_NAME,"arguments":args}]}}),
                        ];
                        let sse = evs.into_iter().map(|e| format!("data: {e}\n\n")).collect::<String>();
                        ResponseTemplate::new(200)
                            .insert_header("content-type", "text/event-stream")
                            .set_body_string(sse)
                    }
                    _ => {
                        let evs = [
                            json!({"type":"response.created","response":{"id":"r_stream_3"}}),
                            json!({"type":"response.output_text.delta","delta":"72F"}),
                            json!({"type":"response.completed","response":{"id":"r_stream_3","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"72F"}]}]}}),
                        ];
                        let sse = evs.into_iter().map(|e| format!("data: {e}\n\n")).collect::<String>();
                        ResponseTemplate::new(200)
                            .insert_header("content-type", "text/event-stream")
                            .set_body_string(sse)
                    }
                }
            } else {
                let body = match i % 3 {
                    0 => json!({
                        "id": "r_1",
                        "output": [{"type":"function_call","call_id":"call_r","name":ROUTER_TOOL_NAME,"arguments":"{\"query\":\"weather\"}"}]
                    }),
                    1 => json!({
                        "id": "r_2",
                        "output": [{"type":"function_call","call_id":"call_w","name":"get_weather","arguments":"{\"city\":\"Paris\"}"}]
                    }),
                    _ => json!({
                        "id": "r_3",
                        "output": [{"type":"message","role":"assistant","content":[{"type":"output_text","text":"72F"}]}]
                    }),
                };
                ResponseTemplate::new(200).set_body_json(body)
            }
        })
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new();
    reg.register(Arc::new(WeatherTool)).await.or_fail();
    reg.register(Arc::new(CalcTool)).await.or_fail();
    reg.register(Arc::new(PinnedTool)).await.or_fail();

    // 1. Unary Responses in Dynamic mode
    let dynamic_opts = ChatOptions {
        base_url: server.uri(),
        api_key: secrecy::SecretString::from("sk-test".to_string()),
        model: "mock".into(),
        max_tool_rounds: 6,
        tool_mode: ToolMode::Dynamic,
        tool_route_model: Some("mock".into()),
        ..Default::default()
    };
    let unary_out = superglue::responses::complete_with_tools(
        &http,
        &reg,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        "Weather in Paris?",
        &dynamic_opts,
    )
    .await
    .or_fail();
    assert_eq!(unary_out.content.as_deref(), Some("72F"));

    // 2. Streaming Responses in Code mode
    let code_opts = ChatOptions {
        tool_mode: ToolMode::Code,
        ..dynamic_opts
    };
    let mut streamed = String::new();
    let stream_out = superglue::responses::stream_complete_with_tools(
        &http,
        &reg,
        &HookRegistry::new(),
        &GuardrailRegistry::new(),
        vec![ChatMessage::text("user", "Weather in Paris?")],
        &code_opts,
        StreamCallbacks::new(|d: String| streamed.push_str(&d), |_| {}),
    )
    .await
    .or_fail();
    assert_eq!(streamed, "72F");
    assert_eq!(stream_out.content, "72F");

    let seen = seen_tools.lock().await;
    // Dynamic: round 0 has [request_tools, get_time], round 1 has [get_weather, get_time]
    assert_eq!(
        seen[0],
        vec![ROUTER_TOOL_NAME.to_string(), "get_time".to_string()]
    );
    assert_eq!(
        seen[1],
        vec!["get_time".to_string(), "get_weather".to_string()]
    );
    // Code stream: round 3 has [request_tools, get_time], round 4 has [code, get_time]
    assert_eq!(
        seen[3],
        vec![ROUTER_TOOL_NAME.to_string(), "get_time".to_string()]
    );
    assert_eq!(
        seen[4],
        vec![CODE_TOOL_NAME.to_string(), "get_time".to_string()]
    );
}

#[tokio::test]
async fn code_mode_multiturn_conversation_calls_code_directly_on_turn_two() {
    let server = MockServer::start().await;
    let n = Arc::new(AtomicU32::new(0));
    let n2 = Arc::clone(&n);
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |_req: &wiremock::Request| {
            let body = match n2.fetch_add(1, Ordering::SeqCst) {
                0 => router_call_response(),
                1 => route_resolve_response(),
                2 => code_tool_call_response(),
                3 => final_text_response(),
                // Turn 2: model immediately emits `code` without re-calling `request_tools`.
                4 => json!({
                    "model": "mock",
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [{
                                "id": "call_code_turn2",
                                "type": "function",
                                "function": {
                                    "name": CODE_TOOL_NAME,
                                    "arguments": "{\"source\":\"const w = await tools.get_weather({city:\\\"Lyon\\\"}); return {city: w.city, temp: w.temp};\"}"
                                }
                            }]
                        },
                        "finish_reason": "tool_calls"
                    }]
                }),
                _ => json!({
                    "model": "mock",
                    "choices": [{
                        "message": {"role": "assistant", "content": "72F in Lyon."},
                        "finish_reason": "stop"
                    }]
                }),
            };
            ResponseTemplate::new(200).set_body_json(body)
        })
        .mount(&server)
        .await;

    let http = HttpClient::new(ClientConfig::default()).or_fail();
    let reg = ToolRegistry::new();
    reg.register(Arc::new(WeatherTool)).await.or_fail();
    reg.register(Arc::new(CalcTool)).await.or_fail();
    let hooks = HookRegistry::new();
    let guardrails = GuardrailRegistry::new();
    let opts = ChatOptions {
        base_url: server.uri(),
        api_key: secrecy::SecretString::from("sk-test".to_string()),
        model: "mock".into(),
        max_tool_rounds: 6,
        tool_mode: ToolMode::Code,
        tool_route_model: Some("mock".into()),
        ..Default::default()
    };

    let mut conv = superglue::chat::Conversation::new();
    conv.push_user("Weather in Paris?");
    let turn1 = conv
        .complete(&http, &reg, &hooks, &guardrails, &opts)
        .await
        .or_fail();
    assert_eq!(turn1.content.as_deref(), Some("It is 72F in Paris."));

    conv.push_user("And what about Lyon?");
    let turn2 = conv
        .complete(&http, &reg, &hooks, &guardrails, &opts)
        .await
        .or_fail();
    assert_eq!(turn2.content.as_deref(), Some("72F in Lyon."));
    let code_turn2 = turn2
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "tool" && m.name.as_deref() == Some(CODE_TOOL_NAME))
        .and_then(|m| m.content.as_ref())
        .and_then(|c| c.as_text())
        .or_fail();
    let parsed: serde_json::Value = serde_json::from_str(code_turn2).or_fail();
    assert_eq!(parsed["ok"], true);
    assert_eq!(parsed["result"]["city"], "Lyon");
}

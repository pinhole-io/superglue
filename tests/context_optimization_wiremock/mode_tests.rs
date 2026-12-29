use super::*;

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

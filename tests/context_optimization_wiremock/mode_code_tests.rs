use super::*;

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

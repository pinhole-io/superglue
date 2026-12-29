use super::*;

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

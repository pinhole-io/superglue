use super::*;

#[test]
fn extract_sse_error_message_from_error_event() {
    let v = json!({
        "type": "error",
        "error": {
            "type": "rate_limit_error",
            "message": "Rate limit reached"
        }
    });
    assert_eq!(
        extract_sse_error_message(&v),
        Some("rate_limit_error: Rate limit reached".to_string())
    );
}

#[test]
fn assistant_reasoning_item_is_replayed_before_the_function_call() {
    let messages = vec![ChatMessage {
        role: "assistant".into(),
        content: None,
        tool_calls: Some(vec![ToolCall {
            id: "call_1".into(),
            kind: "function".into(),
            function: FunctionCall {
                name: "echo".into(),
                arguments: "{}".into(),
            },
        }]),
        tool_call_id: None,
        name: None,
        refusal: None,
        provider_blocks: Some(vec![json!({
            "type": "reasoning",
            "id": "rs_1",
            "encrypted_content": "blob",
            "summary": []
        })]),
    }];
    let ResponseInput::Items(items) = chat_messages_to_response_input(&messages) else {
        panic!("expected items");
    };
    assert_eq!(items.len(), 2);
    let ResponseInputItem::Raw(reasoning) = &items[0] else {
        panic!("expected raw reasoning");
    };
    assert_eq!(reasoning["encrypted_content"], "blob");
    let ResponseInputItem::FunctionCall { call_id, .. } = &items[1] else {
        panic!("expected function call");
    };
    assert_eq!(call_id, "call_1");
    let wire = serde_json::to_value(&items[0]).or_fail();
    assert!(wire.get("Raw").is_none());
    assert_eq!(wire["type"], "reasoning");
    assert_eq!(wire["id"], "rs_1");
}

use super::*;

#[tokio::test]
async fn output_text_done_recovers_message_text() {
    let v = output_text_done_event("hello from output_text.done");
    let mut round_state = ResponsesStreamRound::default();
    let mut deltas = Vec::new();

    apply_responses_stream_event(ApplyResponsesStreamEvent {
        v: &v,
        event_type: "response.output_text.done",
        round_state: &mut round_state,
        on_delta: &mut |d| deltas.push(d),
        on_reasoning_delta: &mut |_reasoning| {},
        status_emitter: None,
        request_id: "req-1",
        round: 1,
        model: "gpt-test",
    })
    .await;

    assert_eq!(round_state.content, "hello from output_text.done");
    assert_eq!(deltas, vec!["hello from output_text.done".to_string()]);
}

#[test]
fn resolve_sse_event_type_prefers_json_then_sse_line() {
    let with_json = json!({"type": "response.completed"});
    assert_eq!(
        resolve_sse_event_type(Some("response.output_item.done"), &with_json),
        "response.completed"
    );
    let without_json = json!({"item": {}});
    assert_eq!(
        resolve_sse_event_type(Some("response.output_item.done"), &without_json),
        "response.output_item.done"
    );
}

#[test]
fn function_call_output_item_accepts_id_alias() {
    let item = json!({
        "type": "function_call",
        "id": "call_alias",
        "name": "echo",
        "arguments": "{\"x\":1}"
    });
    let parsed: ResponseOutputItem = serde_json::from_value(item).or_fail_with("parse");
    match parsed {
        ResponseOutputItem::FunctionCall {
            id,
            call_id,
            name,
            arguments,
        } => {
            assert_eq!(id.as_deref(), Some("call_alias"));
            assert!(call_id.is_empty());
            assert_eq!(effective_function_call_id(&call_id, &id), "call_alias");
            assert_eq!(name, "echo");
            assert_eq!(arguments, "{\"x\":1}");
        }
        other => panic!("unexpected variant: {other:?}"),
    }
}

#[test]
fn chat_completion_chunk_without_id_is_accepted() {
    let chunk: ChatCompletionChunk = serde_json::from_value(json!({
        "choices": [{
            "index": 0,
            "delta": { "content": "hello" },
            "finish_reason": null
        }]
    }))
    .or_fail();
    let mut round_state = ResponsesStreamRound::default();
    let mut deltas = Vec::new();
    assert!(apply_chat_completion_chunk_event(
        &chunk,
        &mut round_state,
        &mut |d| deltas.push(d),
        &mut |_| {},
    ));
    assert_eq!(round_state.content, "hello");
    assert_eq!(deltas, vec!["hello".to_string()]);
}

#[test]
fn function_call_with_item_id_and_call_id_deserializes() {
    let j = json!({
        "id": "fc_abc",
        "type": "function_call",
        "status": "completed",
        "arguments": "{\"path\":\".\"}",
        "call_id": "call_xyz",
        "name": "list_dir"
    });
    let parsed = serde_json::from_value::<ResponseOutputItem>(j.clone());
    assert!(parsed.is_ok(), "parse failed: {:?}", parsed.err());
    match parsed.or_fail() {
        ResponseOutputItem::FunctionCall {
            id,
            call_id,
            name,
            arguments,
        } => {
            assert_eq!(id.as_deref(), Some("fc_abc"));
            assert_eq!(call_id, "call_xyz");
            assert_eq!(name, "list_dir");
            assert_eq!(arguments, "{\"path\":\".\"}");
        }
        other => panic!("unexpected variant: {other:?}"),
    }
}

#[test]
fn explicit_call_id_ignores_item_id_alias() {
    let event = json!({
        "type": "response.function_call_arguments.done",
        "item_id": "fc_abc",
        "name": "list_dir",
        "arguments": "{\"path\":\".\"}"
    });
    assert!(explicit_call_id_from_value(&event).is_none());
    let with_call_id = json!({
        "type": "response.function_call_arguments.done",
        "item_id": "fc_abc",
        "call_id": "call_xyz",
        "name": "list_dir",
        "arguments": "{\"path\":\".\"}"
    });
    assert_eq!(
        explicit_call_id_from_value(&with_call_id).as_deref(),
        Some("call_xyz")
    );
}

#[test]
fn completed_output_overrides_stale_streamed_function_call_ids() {
    let mut round_state = ResponsesStreamRound::default();
    round_state.function_calls.push(StreamedFunctionCall {
        call_id: "fc_wrong".into(),
        name: "list_dir".into(),
        arguments: "{\"path\":\".\"}".into(),
    });
    round_state.raw_output = vec![ResponseOutputItem::FunctionCall {
        id: Some("fc_abc".into()),
        call_id: "call_xyz".into(),
        name: "list_dir".into(),
        arguments: "{\"path\":\".\"}".into(),
    }];

    let resolved = resolve_round_function_calls(&round_state);
    assert_eq!(resolved.len(), 1);
    assert_eq!(resolved[0].call_id, "call_xyz");
}

#[test]
fn resolve_keeps_streamed_arguments_when_output_item_is_empty() {
    let mut round_state = ResponsesStreamRound::default();
    round_state.function_calls.push(StreamedFunctionCall {
        call_id: "call_1".into(),
        name: String::new(),
        arguments: "{\"query\":\"intuit IES\"}".into(),
    });
    round_state.raw_output = vec![ResponseOutputItem::FunctionCall {
        id: None,
        call_id: "call_1".into(),
        name: "web_search".into(),
        arguments: String::new(),
    }];

    let resolved = resolve_round_function_calls(&round_state);
    assert_eq!(resolved.len(), 1);
    assert_eq!(resolved[0].name, "web_search");
    assert_eq!(resolved[0].arguments, "{\"query\":\"intuit IES\"}");
}

#[test]
fn resolve_prefers_streamed_call_ids_when_completed_only_has_fc() {
    let mut round_state = ResponsesStreamRound::default();
    round_state.function_calls.push(StreamedFunctionCall {
        call_id: "call_xyz".into(),
        name: "list_dir".into(),
        arguments: "{\"path\":\".\"}".into(),
    });
    round_state.raw_output = vec![ResponseOutputItem::FunctionCall {
        id: Some("fc_abc".into()),
        call_id: String::new(),
        name: "list_dir".into(),
        arguments: "{\"path\":\".\"}".into(),
    }];

    let resolved = resolve_round_function_calls(&round_state);
    assert_eq!(resolved[0].call_id, "call_xyz");
}

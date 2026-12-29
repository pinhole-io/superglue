use super::*;
use crate::fixture::Fixture as _;
use crate::images::{ImageStore, resolve_message_content};
use crate::providers::resolve_provider;
use serde_json::json;

mod field_tests;
mod output_tests;
mod replayed_tests;
mod response_tests;
mod turn_tests;

#[test]
fn reset_chain_clears_previous_response_and_tool_input() {
    let mut prev = Some("resp_123".into());
    let mut tool_input = Some(vec![ResponseInputItem::FunctionCallOutput {
        call_id: "call_1".into(),
        output: "{}".into(),
    }]);
    reset_chain_after_context_mutation(&mut prev, &mut tool_input);
    assert!(prev.is_none());
    assert!(tool_input.is_none());
}

fn completed_event_with_message(text: &str) -> Value {
    json!({
        "type": "response.completed",
        "response": {
            "id": "resp_test",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        { "type": "output_text", "text": text }
                    ]
                }
            ]
        }
    })
}

fn output_item_done_event(text: &str) -> Value {
    json!({
        "type": "response.output_item.done",
        "output_index": 0,
        "item": {
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [
                { "type": "output_text", "text": text }
            ]
        }
    })
}

fn output_item_done_function_call() -> Value {
    json!({
        "type": "response.output_item.done",
        "output_index": 0,
        "item": {
            "type": "function_call",
            "call_id": "call_1",
            "name": "echo",
            "arguments": "{\"x\":1}"
        }
    })
}

fn content_part_done_event(text: &str) -> Value {
    json!({
        "type": "response.content_part.done",
        "item_id": "msg_1",
        "output_index": 0,
        "content_index": 0,
        "part": {
            "type": "output_text",
            "text": text,
            "annotations": []
        }
    })
}

fn output_text_done_event(text: &str) -> Value {
    json!({
        "type": "response.output_text.done",
        "item_id": "msg_1",
        "output_index": 0,
        "content_index": 0,
        "text": text
    })
}

#[tokio::test]
async fn completed_event_recovers_message_text_when_no_deltas() {
    let v = completed_event_with_message("# Hello\n\n- **bold** item");
    let mut round_state = ResponsesStreamRound::default();
    let mut deltas = Vec::new();

    apply_responses_stream_event(ApplyResponsesStreamEvent {
        v: &v,
        event_type: "response.completed",
        round_state: &mut round_state,
        on_delta: &mut |d| deltas.push(d),
        on_reasoning_delta: &mut |_reasoning| {},
        status_emitter: None,
        request_id: "req-1",
        round: 1,
        model: "gpt-test",
    })
    .await;

    assert_eq!(round_state.content, "# Hello\n\n- **bold** item");
    assert_eq!(deltas, vec!["# Hello\n\n- **bold** item".to_string()]);
    assert_eq!(round_state.response_id, "resp_test");
}

#[tokio::test]
async fn completed_event_does_not_override_streamed_content() {
    let v = completed_event_with_message("from completed event");
    let mut round_state = ResponsesStreamRound {
        content: "already streamed".into(),
        ..Default::default()
    };
    let mut deltas = Vec::new();

    apply_responses_stream_event(ApplyResponsesStreamEvent {
        v: &v,
        event_type: "response.completed",
        round_state: &mut round_state,
        on_delta: &mut |d| deltas.push(d),
        on_reasoning_delta: &mut |_reasoning| {},
        status_emitter: None,
        request_id: "req-1",
        round: 1,
        model: "gpt-test",
    })
    .await;

    assert_eq!(round_state.content, "already streamed");
    assert!(deltas.is_empty());
}

#[tokio::test]
async fn output_item_done_recovers_message_text() {
    let v = output_item_done_event("hello from item done");
    let mut round_state = ResponsesStreamRound::default();
    let mut deltas = Vec::new();

    apply_responses_stream_event(ApplyResponsesStreamEvent {
        v: &v,
        event_type: "response.output_item.done",
        round_state: &mut round_state,
        on_delta: &mut |d| deltas.push(d),
        on_reasoning_delta: &mut |_reasoning| {},
        status_emitter: None,
        request_id: "req-1",
        round: 1,
        model: "gpt-test",
    })
    .await;

    assert_eq!(round_state.content, "hello from item done");
    assert_eq!(deltas, vec!["hello from item done".to_string()]);
    assert_eq!(round_state.raw_output.len(), 1);
}

#[tokio::test]
async fn output_item_done_does_not_duplicate_streamed_content() {
    let v = output_item_done_event("from item done");
    let mut round_state = ResponsesStreamRound {
        content: "already streamed".into(),
        ..Default::default()
    };
    let mut deltas = Vec::new();

    apply_responses_stream_event(ApplyResponsesStreamEvent {
        v: &v,
        event_type: "response.output_item.done",
        round_state: &mut round_state,
        on_delta: &mut |d| deltas.push(d),
        on_reasoning_delta: &mut |_reasoning| {},
        status_emitter: None,
        request_id: "req-1",
        round: 1,
        model: "gpt-test",
    })
    .await;

    assert_eq!(round_state.content, "already streamed");
    assert!(deltas.is_empty());
}

#[tokio::test]
async fn output_item_done_recovers_function_call() {
    let v = output_item_done_function_call();
    let mut round_state = ResponsesStreamRound::default();

    apply_responses_stream_event(ApplyResponsesStreamEvent {
        v: &v,
        event_type: "response.output_item.done",
        round_state: &mut round_state,
        on_delta: &mut |_delta| {},
        on_reasoning_delta: &mut |_reasoning| {},
        status_emitter: None,
        request_id: "req-1",
        round: 1,
        model: "gpt-test",
    })
    .await;

    assert_eq!(round_state.function_calls.len(), 1);
    assert_eq!(round_state.function_calls[0].name, "echo");
    assert_eq!(round_state.function_calls[0].arguments, "{\"x\":1}");
}

#[tokio::test]
async fn arguments_done_without_name_keeps_arguments_until_item_done() {
    let mut round_state = ResponsesStreamRound::default();
    apply_responses_stream_event(ApplyResponsesStreamEvent {
        v: &json!({
            "type": "response.function_call_arguments.done",
            "call_id": "call_1",
            "arguments": "{\"query\":\"intuit IES\"}"
        }),
        event_type: "response.function_call_arguments.done",
        round_state: &mut round_state,
        on_delta: &mut |_delta| {},
        on_reasoning_delta: &mut |_reasoning| {},
        status_emitter: None,
        request_id: "req-1",
        round: 1,
        model: "gpt-6-luna",
    })
    .await;
    apply_responses_stream_event(ApplyResponsesStreamEvent {
        v: &json!({
            "type": "response.output_item.done",
            "item": {
                "type": "function_call",
                "call_id": "call_1",
                "name": "web_search",
                "arguments": ""
            }
        }),
        event_type: "response.output_item.done",
        round_state: &mut round_state,
        on_delta: &mut |_delta| {},
        on_reasoning_delta: &mut |_reasoning| {},
        status_emitter: None,
        request_id: "req-1",
        round: 1,
        model: "gpt-6-luna",
    })
    .await;

    assert_eq!(round_state.function_calls.len(), 1);
    assert_eq!(round_state.function_calls[0].name, "web_search");
    assert_eq!(
        round_state.function_calls[0].arguments,
        "{\"query\":\"intuit IES\"}"
    );
}

#[tokio::test]
async fn completed_event_parses_output_per_item_on_batch_failure() {
    let v = json!({
        "type": "response.completed",
        "response": {
            "id": "resp_test",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        { "type": "output_text", "text": "recovered" }
                    ]
                },
                { "type": "unknown_future_type", "data": 1 }
            ]
        }
    });
    let mut round_state = ResponsesStreamRound::default();
    let mut deltas = Vec::new();

    apply_responses_stream_event(ApplyResponsesStreamEvent {
        v: &v,
        event_type: "response.completed",
        round_state: &mut round_state,
        on_delta: &mut |d| deltas.push(d),
        on_reasoning_delta: &mut |_reasoning| {},
        status_emitter: None,
        request_id: "req-1",
        round: 1,
        model: "gpt-test",
    })
    .await;

    assert_eq!(round_state.content, "recovered");
    assert_eq!(deltas, vec!["recovered".to_string()]);
}

#[tokio::test]
async fn terminal_events_stop_the_stream_reader() {
    for event_type in [
        "response.completed",
        "response.incomplete",
        "response.failed",
    ] {
        let mut round_state = ResponsesStreamRound::default();
        apply_responses_stream_event(ApplyResponsesStreamEvent {
            v: &json!({ "type": event_type, "response": { "id": "resp_test" } }),
            event_type,
            round_state: &mut round_state,
            on_delta: &mut |_delta| {},
            on_reasoning_delta: &mut |_reasoning| {},
            status_emitter: None,
            request_id: "req-1",
            round: 1,
            model: "gpt-test",
        })
        .await;
        assert!(round_state.terminal, "{event_type} should end the round");
    }

    let mut mid_round = ResponsesStreamRound::default();
    apply_responses_stream_event(ApplyResponsesStreamEvent {
        v: &json!({ "type": "response.output_text.delta", "delta": "hi" }),
        event_type: "response.output_text.delta",
        round_state: &mut mid_round,
        on_delta: &mut |_delta| {},
        on_reasoning_delta: &mut |_reasoning| {},
        status_emitter: None,
        request_id: "req-1",
        round: 1,
        model: "gpt-test",
    })
    .await;
    assert!(!mid_round.terminal, "deltas must not end the round");
}

#[test]
fn anthropic_message_stop_is_terminal() {
    use crate::providers::anthropic_stream::AnthropicStreamAccumulator as Acc;
    assert!(Acc::is_terminal_sse_data(r#"{"type":"message_stop"}"#));
    assert!(Acc::is_terminal_sse_data("[DONE]"));
    assert!(!Acc::is_terminal_sse_data(
        r#"{"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}"#
    ));
}

#[tokio::test]
async fn content_part_done_recovers_message_text() {
    let v = content_part_done_event("hello from content part");
    let mut round_state = ResponsesStreamRound::default();
    let mut deltas = Vec::new();

    apply_responses_stream_event(ApplyResponsesStreamEvent {
        v: &v,
        event_type: "response.content_part.done",
        round_state: &mut round_state,
        on_delta: &mut |d| deltas.push(d),
        on_reasoning_delta: &mut |_reasoning| {},
        status_emitter: None,
        request_id: "req-1",
        round: 1,
        model: "gpt-test",
    })
    .await;

    assert_eq!(round_state.content, "hello from content part");
    assert_eq!(deltas, vec!["hello from content part".to_string()]);
}

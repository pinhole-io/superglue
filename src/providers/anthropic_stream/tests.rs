use super::*;

use crate::fixture::Fixture as _;

#[test]
fn message_delta_usage_merges_with_message_start() {
    let start = r#"{"type":"message_start","message":{"usage":{"input_tokens":10,"cache_read_input_tokens":80,"cache_creation_input_tokens":5,"output_tokens":1}}}"#;
    let delta = r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":7}}"#;
    let mut acc = AnthropicStreamAccumulator::new();
    let mut streamed = None;
    for frame in [start, delta] {
        acc.apply_sse_data(frame).or_fail();
        AnthropicStreamAccumulator::apply_usage_from_sse_data(&mut streamed, frame).or_fail();
    }
    for usage in [acc.into_round_outcome().usage, streamed] {
        let usage = usage.or_fail_with("usage");
        assert_eq!(usage.prompt_tokens, 95);
        assert_eq!(usage.cached_tokens, Some(80));
        assert_eq!(usage.completion_tokens, 7);
        assert_eq!(usage.total_tokens, 102);
    }
}

#[test]
fn interleaved_thinking_keeps_each_signature_and_redacted_block() {
    let mut acc = AnthropicStreamAccumulator::new();
    for event in [
        r#"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}"#,
        r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"first"}}"#,
        r#"{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig-a"}}"#,
        r#"{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"echo"}}"#,
        r#"{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"x\":1}"}}"#,
        r#"{"type":"content_block_start","index":2,"content_block":{"type":"redacted_thinking","data":"redacted"}}"#,
        r#"{"type":"content_block_start","index":3,"content_block":{"type":"thinking","thinking":""}}"#,
        r#"{"type":"content_block_delta","index":3,"delta":{"type":"thinking_delta","thinking":"second"}}"#,
        r#"{"type":"content_block_delta","index":3,"delta":{"type":"signature_delta","signature":"sig-b"}}"#,
        r#"{"type":"content_block_start","index":4,"content_block":{"type":"text","text":""}}"#,
        r#"{"type":"content_block_delta","index":4,"delta":{"type":"text_delta","text":"done"}}"#,
    ] {
        acc.apply_sse_data(event).or_fail();
    }
    let outcome = acc.into_round_outcome();
    let blocks = outcome.provider_blocks.or_fail_with("blocks");
    assert_eq!(blocks[0]["thinking"], "first");
    assert_eq!(blocks[0]["signature"], "sig-a");
    assert_eq!(blocks[1]["type"], "tool_use");
    assert_eq!(blocks[2]["type"], "redacted_thinking");
    assert_eq!(blocks[2]["data"], "redacted");
    assert_eq!(blocks[3]["thinking"], "second");
    assert_eq!(blocks[3]["signature"], "sig-b");
    assert_eq!(blocks[4]["text"], "done");
    assert_eq!(outcome.content, "done");
    assert_eq!(outcome.tool_calls.len(), 1);
}

use super::*;

use crate::fixture::Fixture as _;

#[test]
fn fast_chunk_borrows_plain_text_delta() {
    let data = r#"{"id":"c1","choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":null}],"usage":null}"#;
    let FastChatChunkResult::One(choice) = try_parse_fast_chat_chunk(data).or_fail() else {
        panic!("expected single choice");
    };
    assert!(matches!(choice.delta.content, Some(Cow::Borrowed("hello"))));
    assert!(choice.finish_reason.is_none());
}

#[test]
fn fast_chunk_falls_back_on_usage_or_tool_calls() {
    let with_usage = r#"{"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":2}}"#;
    assert!(try_parse_fast_chat_chunk(with_usage).is_none());

    let with_tools = r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"1"}]}}]}"#;
    assert!(try_parse_fast_chat_chunk(with_tools).is_none());

    let multi = r#"{"choices":[{"delta":{"content":"a"}},{"delta":{"content":"b"}}]}"#;
    assert!(try_parse_fast_chat_chunk(multi).is_none());
}

use super::*;
use crate::openai::FunctionCall;

#[test]
fn passthrough_aaak_context_preserves_existing_block() {
    let msg = ChatMessage::text("user", "[AAAK CTX]\nUSR: rate limits 3000 RPM\n[/AAAK CTX]");
    let out = passthrough_aaak_context(&[msg]);
    assert!(out.contains("rate limits 3000 RPM"));
}

#[test]
fn encode_tool_round_flattens_json() {
    let tc = ToolCall {
        id: "1".into(),
        kind: "function".into(),
        function: FunctionCall {
            name: "get_config".into(),
            arguments: "{}".into(),
        },
    };
    let tool_msg = ChatMessage {
        role: "tool".into(),
        content: Some(MessageContent::Text(
            r#"{"pool_size":10,"timeout_ms":8500}"#.into(),
        )),
        tool_calls: None,
        tool_call_id: Some("1".into()),
        name: Some("get_config".into()),
        refusal: None,
        provider_blocks: None,
    };
    let mut id_to_name = std::collections::HashMap::new();
    id_to_name.insert("1".into(), "get_config".into());
    let out = AaakCompressor::encode_tool_round(&[tc], &[tool_msg], &id_to_name);
    assert!(out.starts_with("[AT]"));
    assert!(out.contains("pool_size=10"));
    assert!(out.contains("timeout_ms=8500"));
}

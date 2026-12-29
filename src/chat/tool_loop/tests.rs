use crate::openai::ChatMessage;

#[test]
fn a_finished_agent_result_closes_the_tool_round() {
    let finished = r#"{"finished":true,"close_tools":true,"message":"done"}"#;
    let messages = vec![
        ChatMessage::text("assistant", "checking"),
        ChatMessage::text("tool", r#"{"ok":true}"#),
        ChatMessage::text("tool", finished),
    ];
    assert!(super::tool_round_closes(&messages));
    let earlier = vec![
        ChatMessage::text("tool", finished),
        ChatMessage::text("assistant", "next"),
        ChatMessage::text("tool", r#"{"ok":true}"#),
    ];
    assert!(!super::tool_round_closes(&earlier));
}

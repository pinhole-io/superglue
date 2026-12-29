use super::*;

#[test]
fn turn_context_leads_full_history_and_is_not_repeated_on_a_chain() {
    use crate::chat::SystemPromptBlock;

    let options = ChatOptions {
        volatile_suffix_blocks: Some(vec![
            SystemPromptBlock::uncached("agent persona"),
            SystemPromptBlock::uncached(""),
        ]),
        ..Default::default()
    };
    let messages = vec![ChatMessage::text("user", "hi")];
    let turn_context = TurnContext::new(&options, &messages);
    let request = turn_context.apply(&messages);
    let tool_input = Some(vec![ResponseInputItem::FunctionCallOutput {
        call_id: "call_1".into(),
        output: "{}".into(),
    }]);

    let ResponseInput::Items(full) = response_input_for(true, &request, &None, &tool_input) else {
        panic!("expected items");
    };
    assert!(matches!(
        full.as_slice(),
        [ResponseInputItem::Message { role, content }]
            if role == "user"
                && content == "<turn_context>\nagent persona\n</turn_context>\n\nhi"
    ));

    let ResponseInput::Items(chained) =
        response_input_for(true, &request, &Some("resp_1".into()), &tool_input)
    else {
        panic!("expected items");
    };
    assert!(matches!(
        chained.as_slice(),
        [ResponseInputItem::FunctionCallOutput { .. }]
    ));
}

#[test]
fn turn_context_without_a_user_goes_into_instructions() {
    use crate::chat::SystemPromptBlock;

    let options = ChatOptions {
        system_prompt: Some("base".into()),
        volatile_suffix_blocks: Some(vec![SystemPromptBlock::uncached("todos")]),
        ..Default::default()
    };
    let turn_context = TurnContext::new(&options, &[ChatMessage::text("assistant", "hi")]);
    assert_eq!(
        response_instructions(&options, &turn_context).as_deref(),
        Some("base\n\n<turn_context>\ntodos\n</turn_context>")
    );
}

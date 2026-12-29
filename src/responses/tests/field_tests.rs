use super::*;

#[test]
fn shape_responses_body_keeps_fields_for_openai_and_xai() {
    let mut openai_body = json!({
        "model": "gpt-4o",
        "previous_response_id": "resp_1",
        "store": true,
        "prompt_cache_key": "key"
    });
    let openai = resolve_provider(&crate::providers::parse_model_ref("openai:gpt-4o"))
        .or_fail_with("openai is chat");
    shape_responses_body(&mut openai_body, openai.as_ref());
    assert_eq!(
        openai_body
            .get("previous_response_id")
            .and_then(|v| v.as_str()),
        Some("resp_1")
    );
    assert_eq!(
        openai_body.get("store").and_then(|v| v.as_bool()),
        Some(true)
    );
    assert_eq!(
        openai_body.get("prompt_cache_key").and_then(|v| v.as_str()),
        Some("key")
    );

    let mut xai_body = json!({
        "model": "xai:grok",
        "previous_response_id": "resp_2",
        "prompt_cache_key": "conv"
    });
    let xai = resolve_provider(&crate::providers::parse_model_ref("xai:grok-4"))
        .or_fail_with("xai is chat");
    shape_responses_body(&mut xai_body, xai.as_ref());
    assert_eq!(
        xai_body
            .get("previous_response_id")
            .and_then(|v| v.as_str()),
        Some("resp_2")
    );
    assert_eq!(
        xai_body.get("prompt_cache_key").and_then(|v| v.as_str()),
        Some("conv")
    );
}

#[test]
fn fast_responses_delta_handles_text_and_reasoning_without_value() {
    let mut round_state = ResponsesStreamRound::default();
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut pending = Vec::new();
    let mut on_delta = |d: String| text.push_str(&d);
    let mut on_reasoning = |d: String| reasoning.push_str(&d);

    assert!(try_apply_fast_responses_delta(
        Some("response.output_text.delta"),
        r#"{"type":"response.output_text.delta","delta":"hello "}"#,
        &mut round_state,
        &mut on_delta,
        &mut on_reasoning,
        Some(&mut pending),
    ));
    assert!(try_apply_fast_responses_delta(
        None,
        r#"{"type":"response.reasoning_text.delta","delta":"think"}"#,
        &mut round_state,
        &mut on_delta,
        &mut on_reasoning,
        Some(&mut pending),
    ));
    // Non-string delta falls back to full Value parsing.
    assert!(!try_apply_fast_responses_delta(
        Some("response.output_text.delta"),
        r#"{"type":"response.output_text.delta","delta":{"text":"nested"}}"#,
        &mut round_state,
        &mut on_delta,
        &mut on_reasoning,
        Some(&mut pending),
    ));
    assert_eq!(text, "hello ");
    assert_eq!(reasoning, "think");
    assert_eq!(pending, vec!["think"]);
}

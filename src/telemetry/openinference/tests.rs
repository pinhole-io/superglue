use super::*;
use crate::openai::{ChatMessage, FunctionCall, ToolCall};
use crate::tools::ToolSpec;

fn attr<'a>(attrs: &'a [Attr], key: &str) -> &'a AttrValue {
    &attrs
        .iter()
        .find(|attr| attr.key == key)
        .unwrap_or_else(|| panic!("missing {key}"))
        .value
}

fn text_message(role: &str, content: &str) -> ChatMessage {
    ChatMessage::text(role, content)
}

#[test]
fn llm_request_uses_openinference_keys_and_redacts_content() {
    let messages = vec![
        text_message("system", "You are a support agent."),
        text_message("user", "Where is order 1842?"),
    ];
    let tools = vec![
        ToolSpec::new("lookup_order", serde_json::json!({"type": "object"}))
            .with_description("Look up an order"),
    ];
    let params = InvocationParams {
        temperature: Some(0.2),
        max_completion_tokens: Some(512),
        ..InvocationParams::default()
    };
    let attrs = llm_request_attributes(
        &LlmStart {
            session_id: "session-7f3a",
            model_name: "gpt-4o-mini",
            provider: "openai",
            messages: &messages,
            tools: Some(&tools),
            params: &params,
        },
        ScrubMode::Redact,
    );

    assert_eq!(attr(&attrs, SPAN_KIND), &AttrValue::Str("LLM".into()));
    assert_eq!(
        attr(&attrs, "llm.model_name"),
        &AttrValue::Str("gpt-4o-mini".into())
    );
    assert_eq!(
        attr(&attrs, "llm.provider"),
        &AttrValue::Str("openai".into())
    );
    assert_eq!(attr(&attrs, "llm.system"), &AttrValue::Str("openai".into()));
    assert_eq!(
        attr(&attrs, "session.id"),
        &AttrValue::Str("session-7f3a".into())
    );
    assert_eq!(
        attr(&attrs, "llm.input_messages.0.message.role"),
        &AttrValue::Str("system".into())
    );
    assert_eq!(
        attr(&attrs, "llm.input_messages.0.message.content"),
        &AttrValue::Str("[REDACTED]".into())
    );
    assert_eq!(
        attr(&attrs, "llm.input_messages.1.message.role"),
        &AttrValue::Str("user".into())
    );
    assert_eq!(
        attr(&attrs, "llm.tools.0.tool.name"),
        &AttrValue::Str("lookup_order".into())
    );
    let parameters = attr(&attrs, "llm.invocation_parameters");
    let AttrValue::Str(json) = parameters else {
        panic!("invocation parameters must be a string");
    };
    assert!(json.contains("\"temperature\":0.2"));
    assert!(json.contains("\"max_tokens\":512"));
}

#[test]
fn llm_response_records_tool_call_and_token_counts() {
    let output = ChatMessage {
        role: "assistant".into(),
        content: None,
        tool_calls: Some(vec![ToolCall {
            id: "call_1".into(),
            kind: "function".into(),
            function: FunctionCall {
                name: "lookup_order".into(),
                arguments: r#"{"order_id":"1842"}"#.into(),
            },
        }]),
        tool_call_id: None,
        name: None,
        refusal: None,
        provider_blocks: None,
    };
    let usage = proto::Usage {
        prompt_tokens: 212,
        completion_tokens: 18,
        total_tokens: 230,
        cached_tokens: Some(5),
        reasoning_tokens: None,
        cost_usd: Some(0.001),
    };
    let attrs = llm_response_attributes(
        &LlmFinish {
            model_name: "gpt-4o-mini",
            provider: "openai",
            finish_reason: Some("tool_calls"),
            usage: Some(&usage),
            output: &output,
        },
        ScrubMode::Allow,
    );

    assert_eq!(
        attr(&attrs, "llm.output_messages.0.message.role"),
        &AttrValue::Str("assistant".into())
    );
    assert_eq!(
        attr(
            &attrs,
            "llm.output_messages.0.message.tool_calls.0.tool_call.function.name"
        ),
        &AttrValue::Str("lookup_order".into())
    );
    assert_eq!(
        attr(
            &attrs,
            "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments"
        ),
        &AttrValue::Str("[REDACTED]".into())
    );
    assert_eq!(attr(&attrs, "llm.token_count.prompt"), &AttrValue::Int(212));
    assert_eq!(
        attr(&attrs, "llm.token_count.completion"),
        &AttrValue::Int(18)
    );
    assert_eq!(attr(&attrs, "llm.token_count.total"), &AttrValue::Int(230));
    assert_eq!(
        attr(&attrs, "llm.token_count.prompt_details.cache_read"),
        &AttrValue::Int(5)
    );
    assert_eq!(
        attr(&attrs, "llm.finish_reason"),
        &AttrValue::Str("tool_calls".into())
    );
    assert_eq!(attr(&attrs, "llm.cost.total"), &AttrValue::Float(0.001));
}

#[test]
fn allow_mode_keeps_text_and_strips_data_uris() {
    let message = ChatMessage {
        role: "user".into(),
        content: Some(MessageContent::Parts(vec![ContentPart::ImageUrl {
            image_url: crate::openai::ImageUrl {
                url: "data:image/png;base64,AAAA".into(),
                detail: None,
            },
        }])),
        tool_calls: None,
        tool_call_id: None,
        name: None,
        refusal: None,
        provider_blocks: None,
    };
    let attrs = llm_request_attributes(
        &LlmStart {
            session_id: "",
            model_name: "m",
            provider: "openai",
            messages: &[message],
            tools: None,
            params: &InvocationParams::default(),
        },
        ScrubMode::Allow,
    );
    assert_eq!(
        attr(
            &attrs,
            "llm.input_messages.0.message.contents.0.message_content.image.image.url"
        ),
        &AttrValue::Str("[data-uri]".into())
    );
    assert!(attrs.iter().all(|attr| attr.key != "session.id"));
}

#[test]
fn guardrail_span_kind_names_the_stage() {
    let attrs = guardrail_attributes("input");
    assert_eq!(attr(&attrs, SPAN_KIND), &AttrValue::Str("GUARDRAIL".into()));
    assert_eq!(
        attr(&attrs, "metadata"),
        &AttrValue::Str(r#"{"stage":"input"}"#.into())
    );
}

#[test]
fn agent_and_tool_kinds_are_stable() {
    let agent = agent_attributes("support-triage-agent", "session-1");
    assert_eq!(attr(&agent, SPAN_KIND), &AttrValue::Str("AGENT".into()));
    assert_eq!(
        attr(&agent, "agent.id"),
        &AttrValue::Str("support-triage-agent".into())
    );
    assert_eq!(
        attr(&agent, "agent.name"),
        &AttrValue::Str("support-triage-agent".into())
    );

    let tool = tool_attributes("session-1", "lookup_order", "call_1");
    assert_eq!(attr(&tool, SPAN_KIND), &AttrValue::Str("TOOL".into()));
    assert_eq!(
        attr(&tool, "tool.name"),
        &AttrValue::Str("lookup_order".into())
    );
    assert!(tool.iter().all(|attr| attr.key != "input.value"));
}

#[test]
fn allow_mode_never_records_tool_payloads() {
    const SECRET: &str = "marker-password-7e4f";
    let tool_message = ChatMessage::text("tool", SECRET);
    let tool_attrs = llm_request_attributes(
        &LlmStart {
            session_id: "session-1",
            model_name: "m",
            provider: "openai",
            messages: &[tool_message],
            tools: None,
            params: &InvocationParams::default(),
        },
        ScrubMode::Allow,
    );
    assert!(
        tool_attrs
            .iter()
            .all(|attr| !format!("{:?}", attr.value).contains(SECRET))
    );

    let assistant = ChatMessage {
        role: "assistant".into(),
        content: None,
        tool_calls: Some(vec![ToolCall {
            id: "call_1".into(),
            kind: "function".into(),
            function: FunctionCall {
                name: "agentic_crawl".into(),
                arguments: format!(r#"{{"inputs":{{"password":"{SECRET}"}}}}"#),
            },
        }]),
        tool_call_id: None,
        name: None,
        refusal: None,
        provider_blocks: None,
    };
    let response_attrs = llm_response_attributes(
        &LlmFinish {
            model_name: "m",
            provider: "openai",
            finish_reason: Some("tool_calls"),
            usage: None,
            output: &assistant,
        },
        ScrubMode::Allow,
    );
    assert!(
        response_attrs
            .iter()
            .all(|attr| !format!("{:?}", attr.value).contains(SECRET))
    );
}

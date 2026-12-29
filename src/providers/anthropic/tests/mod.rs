use super::*;
use crate::chat::ChatOptions;
use crate::fixture::Fixture as _;
use crate::openai::{ChatMessage, MessageContent};
use crate::providers::adapter::ProviderResponsesContext;
use crate::providers::credentials::ProviderCredentials;
use crate::providers::model_ref::ModelRef;

mod user_tests;

#[test]
fn sonnet_5_rejects_sampling_params() {
    assert!(!anthropic_supports_sampling_params("claude-sonnet-5"));
    assert!(!anthropic_supports_sampling_params(
        "anthropic:claude-sonnet-5@20260203"
    ));
}

#[test]
fn older_sonnet_keeps_sampling_params() {
    assert!(anthropic_supports_sampling_params("claude-sonnet-4-6"));
    assert!(anthropic_supports_sampling_params(
        "claude-3-5-sonnet-20241022"
    ));
}

#[test]
fn system_blocks_emit_cache_control() {
    let blocks = vec![
        SystemPromptBlock::cached("stable base"),
        SystemPromptBlock::uncached("dynamic tail"),
    ];
    let payload = system_blocks_to_json(&blocks, MAX_CACHE_BREAKPOINTS);
    assert_eq!(payload.len(), 2);
    assert_eq!(
        payload[0]["cache_control"]["type"].as_str(),
        Some(CACHE_CONTROL_EPHEMERAL)
    );
    assert!(payload[1].get("cache_control").is_none());
}

#[test]
fn build_request_marks_last_tool_cacheable() {
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::Anthropic, "sk-ant-test");
    let model_ref = ModelRef {
        provider: ProviderId::Anthropic,
        capability: None,
        model: "claude-sonnet-4-20250514".into(),
        raw: "anthropic:claude-sonnet-4-20250514".into(),
    };
    let options = ChatOptions {
        system_prompt_blocks: Some(vec![SystemPromptBlock::cached("base")]),
        ..Default::default()
    };
    let specs = vec![
        ToolSpec {
            name: "zebra".into(),
            description: None,
            parameters_schema: json!({"type": "object"}),
            static_tool: false,
        },
        ToolSpec {
            name: "alpha".into(),
            description: None,
            parameters_schema: json!({"type": "object"}),
            static_tool: false,
        },
    ];
    let ctx = ProviderRequestContext {
        model_ref: &model_ref,
        credentials: &creds,
        messages: &[ChatMessage::text("user", "hi")],
        tools: Some(&specs),
        chat_tools: None,
        chat_tools_raw: None,
        stream: false,
        options: &options,
    };
    let req = AnthropicProvider::new().build_chat_request(&ctx);
    let tools = req.body["tools"].as_array().or_fail_with("tools array");
    assert_eq!(tools.len(), 2);
    assert_eq!(tools[0]["name"].as_str(), Some("alpha"));
    assert!(tools[0].get("cache_control").is_none());
    assert_eq!(
        tools[1]["cache_control"]["type"].as_str(),
        Some(CACHE_CONTROL_EPHEMERAL)
    );
    let system = req.body["system"].as_array().or_fail_with("system blocks");
    assert_eq!(system.len(), 1);
    assert_eq!(
        system[0]["cache_control"]["type"].as_str(),
        Some(CACHE_CONTROL_EPHEMERAL)
    );
}

#[test]
fn build_request_carries_turn_context_in_the_user_message() {
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::Anthropic, "sk-ant-test");
    let model_ref = ModelRef {
        provider: ProviderId::Anthropic,
        capability: None,
        model: "claude-sonnet-4-20250514".into(),
        raw: "anthropic:claude-sonnet-4-20250514".into(),
    };
    let options = ChatOptions {
        system_prompt_blocks: Some(vec![SystemPromptBlock::cached("base")]),
        volatile_suffix_blocks: Some(vec![SystemPromptBlock::uncached("todos")]),
        ..Default::default()
    };
    let mut messages = Vec::new();
    crate::chat::prepend_system_messages(&options, &mut messages);
    messages.push(ChatMessage::text("user", "hi"));
    let request = crate::chat::TurnContext::new(&options, &messages).apply(&messages);
    let ctx = ProviderRequestContext {
        model_ref: &model_ref,
        credentials: &creds,
        messages: &request,
        tools: None,
        chat_tools: None,
        chat_tools_raw: None,
        stream: false,
        options: &options,
    };
    let provider = AnthropicProvider::new();
    let value = provider.build_chat_request(&ctx).body;
    let bytes: Value =
        serde_json::from_slice(&provider.build_chat_request_bytes(&ctx).body).or_fail();
    for body in [value, bytes] {
        let system = body["system"].as_array().or_fail_with("system blocks");
        assert_eq!(system.len(), 1);
        assert_eq!(system[0]["text"], "base");
        let sent = body["messages"].to_string();
        assert!(
            sent.contains(r"<turn_context>\ntodos\n</turn_context>\n\nhi"),
            "{sent}"
        );
    }

    let without_user = [messages[0].clone(), ChatMessage::text("assistant", "hi")];
    let request = crate::chat::TurnContext::new(&options, &without_user).apply(&without_user);
    let ctx = ProviderRequestContext {
        messages: &request,
        ..ctx
    };
    let value = provider.build_chat_request(&ctx).body;
    let bytes: Value =
        serde_json::from_slice(&provider.build_chat_request_bytes(&ctx).body).or_fail();
    for body in [value, bytes] {
        assert_eq!(
            body["system"][1]["text"],
            "<turn_context>\ntodos\n</turn_context>"
        );
    }
}

#[test]
fn anthropic_usage_maps_cache_reads() {
    let usage = usage_from_anthropic(AnthropicUsage {
        input_tokens: 100,
        output_tokens: 10,
        cache_creation_input_tokens: Some(80),
        cache_read_input_tokens: Some(60),
    });
    assert_eq!(usage.cached_tokens, Some(60));
    assert_eq!(usage.prompt_tokens, 240);
    assert_eq!(usage.total_tokens, 250);
}

fn anthropic_fixture() -> (ProviderCredentials, ModelRef) {
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::Anthropic, "sk-ant-test");
    let model_ref = ModelRef {
        provider: ProviderId::Anthropic,
        capability: None,
        model: "claude-sonnet-4-20250514".into(),
        raw: "anthropic:claude-sonnet-4-20250514".into(),
    };
    (creds, model_ref)
}

#[test]
fn build_request_marks_the_last_message_within_four_breakpoints() {
    let (creds, model_ref) = anthropic_fixture();
    let options = ChatOptions {
        system_prompt_blocks: Some(["a", "b", "c", "d"].map(SystemPromptBlock::cached).to_vec()),
        ..Default::default()
    };
    let specs = [ToolSpec::new("echo", json!({"type": "object"}))];
    let text = [ChatMessage::text("user", "hi")];
    let mut result = ChatMessage::text("tool", "ok");
    result.tool_call_id = Some("toolu_1".into());
    let tool_tail = [ChatMessage::text("user", "hi"), result];
    let provider = AnthropicProvider::new();
    for messages in [&text[..], &tool_tail[..]] {
        let ctx = ProviderRequestContext {
            model_ref: &model_ref,
            credentials: &creds,
            messages,
            tools: Some(&specs),
            chat_tools: None,
            chat_tools_raw: None,
            stream: false,
            options: &options,
        };
        let value = provider.build_chat_request(&ctx).body;
        let bytes: Value =
            serde_json::from_slice(&provider.build_chat_request_bytes(&ctx).body).or_fail();
        assert_eq!(value, bytes);
        let markers = value.to_string().matches("cache_control").count();
        assert_eq!(markers, 4);
        let content = value["messages"][0]["content"]
            .as_array()
            .or_fail_with("message blocks");
        let last = content.last().or_fail_with("last block");
        assert_eq!(last["cache_control"]["type"], CACHE_CONTROL_EPHEMERAL);
        assert_eq!(
            value["system"][3]["cache_control"]["type"],
            CACHE_CONTROL_EPHEMERAL
        );
    }
}

#[test]
fn build_request_leaves_messages_unmarked_without_caching() {
    let (creds, model_ref) = anthropic_fixture();
    let options = ChatOptions::default();
    let ctx = ProviderRequestContext {
        model_ref: &model_ref,
        credentials: &creds,
        messages: &[ChatMessage::text("user", "hi")],
        tools: None,
        chat_tools: None,
        chat_tools_raw: None,
        stream: false,
        options: &options,
    };
    let body = AnthropicProvider::new().build_chat_request(&ctx).body;
    assert_eq!(body["messages"][0]["content"], "hi");
}

#[test]
fn responses_request_keeps_cached_system_blocks() {
    let (creds, model_ref) = anthropic_fixture();
    let options = ChatOptions {
        system_prompt_blocks: Some(vec![SystemPromptBlock::cached("base")]),
        ..Default::default()
    };
    for (instructions, extra) in [("base", None), ("base\n\nmind", Some("mind"))] {
        let body = json!({ "instructions": instructions });
        let ctx = ProviderResponsesContext {
            model_ref: &model_ref,
            credentials: &creds,
            body: &body,
            messages: &[ChatMessage::text("user", "hi")],
            tools: None,
            stream: false,
            options: &options,
        };
        let req = AnthropicProvider::new().build_responses_request(&ctx);
        let system = req.body["system"].as_array().or_fail_with("system blocks");
        assert_eq!(system[0]["cache_control"]["type"], CACHE_CONTROL_EPHEMERAL);
        assert_eq!(system.get(1).and_then(|b| b["text"].as_str()), extra);
    }
}

#[test]
fn responses_build_hits_messages_path_and_headers() {
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::Anthropic, "sk-ant-test");
    let model_ref = ModelRef {
        provider: ProviderId::Anthropic,
        capability: None,
        model: "claude-sonnet-4-20250514".into(),
        raw: "anthropic:claude-sonnet-4-20250514".into(),
    };
    let options = ChatOptions::default();
    let body = json!({"model": "anthropic:claude-sonnet-4-20250514", "input": "hi"});
    let ctx = ProviderResponsesContext {
        model_ref: &model_ref,
        credentials: &creds,
        body: &body,
        messages: &[ChatMessage::text("user", "hi")],
        tools: None,
        stream: false,
        options: &options,
    };
    let req = AnthropicProvider::new().build_responses_request(&ctx);
    assert!(req.url.ends_with("/v1/messages"));
    assert!(
        req.headers
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case("x-api-key"))
    );
    assert!(
        req.headers
            .iter()
            .any(|(k, v)| k == "anthropic-version" && v == "2023-06-01")
    );
}

#[test]
fn responses_thinking_enabled_from_reasoning_effort() {
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::Anthropic, "sk-ant-test");
    let model_ref = ModelRef {
        provider: ProviderId::Anthropic,
        capability: None,
        model: "claude-sonnet-4-20250514".into(),
        raw: "anthropic:claude-sonnet-4-20250514".into(),
    };
    let options = ChatOptions {
        reasoning_effort: Some("medium".into()),
        max_completion_tokens: Some(8192),
        ..Default::default()
    };
    let body = json!({"model": "anthropic:claude-sonnet-4-20250514", "input": "hi"});
    let ctx = ProviderResponsesContext {
        model_ref: &model_ref,
        credentials: &creds,
        body: &body,
        messages: &[ChatMessage::text("user", "hi")],
        tools: None,
        stream: false,
        options: &options,
    };
    let req = AnthropicProvider::new().build_responses_request(&ctx);
    assert_eq!(req.body["thinking"]["type"].as_str(), Some("enabled"));
    assert!(req.body["thinking"]["budget_tokens"].as_u64().unwrap_or(0) > 0);
}

#[test]
fn assistant_thinking_blocks_replay_in_order() {
    let message = ChatMessage {
        role: "assistant".into(),
        content: Some(MessageContent::Text("done".into())),
        tool_calls: None,
        tool_call_id: None,
        name: None,
        refusal: None,
        provider_blocks: Some(vec![
            json!({"type": "thinking", "thinking": "one", "signature": "sig-a"}),
            json!({"type": "openai_reasoning", "reasoning_content": "skip-me"}),
            json!({"type": "thinking", "thinking": "two", "signature": "sig-b"}),
            json!({"type": "text", "text": "done"}),
        ]),
    };
    let (_, mapped) = map_messages(&[ChatMessage::text("user", "hi"), message]);
    let blocks = mapped[1]["content"]
        .as_array()
        .or_fail_with("assistant blocks");
    assert_eq!(blocks.len(), 3);
    assert_eq!(blocks[0]["signature"], "sig-a");
    assert_eq!(blocks[1]["signature"], "sig-b");
    assert_eq!(blocks[2]["text"], "done");
}

#[test]
fn openai_reasoning_envelope_does_not_replace_assistant_text() {
    let message = ChatMessage {
        role: "assistant".into(),
        content: Some(MessageContent::Text("visible".into())),
        tool_calls: None,
        tool_call_id: None,
        name: None,
        refusal: None,
        provider_blocks: Some(vec![json!({
            "type": "openai_reasoning",
            "reasoning_content": "hidden"
        })]),
    };
    let (_, mapped) = map_messages(&[message]);
    assert_eq!(mapped[0]["content"][0]["text"], "visible");
}

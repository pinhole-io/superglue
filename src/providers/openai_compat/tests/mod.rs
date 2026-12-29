use super::*;
use crate::chat::{ChatOptions, SystemPromptBlock};
use crate::fixture::Fixture as _;
use crate::openai::ChatMessage;
use crate::providers::adapter::ProviderResponsesContext;
use crate::providers::credentials::ProviderCredentials;
use crate::providers::model_ref::ModelRef;

mod request_tests;

fn openrouter_bodies(model: &str, options: &ChatOptions) -> Vec<Value> {
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::OpenRouter, "or-test");
    let model_ref = ModelRef {
        provider: ProviderId::OpenRouter,
        capability: None,
        model: model.into(),
        raw: format!("openrouter:{model}"),
    };
    let provider = OpenAiCompatProvider::new(ProviderId::OpenRouter);
    let messages = [ChatMessage::text("user", "hi")];
    let ctx = ProviderRequestContext {
        model_ref: &model_ref,
        credentials: &creds,
        messages: &messages,
        tools: None,
        chat_tools: None,
        chat_tools_raw: None,
        stream: false,
        options,
    };
    let input = crate::responses::ResponseInput::Text("hi".into());
    let structured = provider.build_responses_request_bytes(&ProviderResponsesBytesContext {
        model_ref: &model_ref,
        credentials: &creds,
        body: ProviderResponsesBody::Structured(crate::providers::adapter::ResponseRequestSpec {
            input: &input,
            instructions: Some("base"),
            tools: None,
            previous_response_id: None,
            tool_choice: None,
            reasoning: None,
            prompt_cache_key: None,
        }),
        messages: &messages,
        tools: None,
        stream: false,
        options,
    });
    let body = json!({"input": "hi"});
    let value = provider.build_responses_request(&ProviderResponsesContext {
        model_ref: &model_ref,
        credentials: &creds,
        body: &body,
        messages: &messages,
        tools: None,
        stream: false,
        options,
    });
    vec![
        provider.build_chat_request(&ctx).body,
        serde_json::from_slice(&provider.build_chat_request_bytes(&ctx).body).or_fail(),
        serde_json::from_slice(&structured.body).or_fail(),
        value.body,
    ]
}

#[test]
fn openrouter_claude_requests_enable_prompt_caching() {
    let mut options = ChatOptions {
        system_prompt_blocks: Some(vec![SystemPromptBlock::cached("base")]),
        ..Default::default()
    };
    for extra in [None, Some(json!({"top_k": 40}))] {
        options.extra_json = extra;
        for body in openrouter_bodies("anthropic/claude-sonnet-4", &options) {
            assert_eq!(body["cache_control"], json!({"type": "ephemeral"}));
        }
        for body in openrouter_bodies("openai/gpt-5", &options) {
            assert!(body.get("cache_control").is_none());
        }
    }
    for body in openrouter_bodies("anthropic/claude-sonnet-4", &ChatOptions::default()) {
        assert!(body.get("cache_control").is_none());
    }
}

#[test]
fn xai_chat_request_sets_conv_id_header_and_cache_key() {
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::Xai, "xai-test");
    let model_ref = ModelRef {
        provider: ProviderId::Xai,
        capability: None,
        model: "grok-4.5".into(),
        raw: "xai:grok-4.5".into(),
    };
    let options = ChatOptions {
        prompt_cache_key: Some("session-abc".into()),
        system_prompt_blocks: Some(vec![SystemPromptBlock::cached("base")]),
        ..Default::default()
    };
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
    let req = OpenAiCompatProvider::new(ProviderId::Xai).build_chat_request(&ctx);
    assert!(
        req.headers
            .iter()
            .any(|(k, v)| k == "x-grok-conv-id" && v == "session-abc")
    );
    assert_eq!(
        req.body.get("prompt_cache_key").and_then(|v| v.as_str()),
        Some("session-abc")
    );
}

#[test]
fn groq_chat_request_omits_prompt_cache_key() {
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::Groq, "gsk-test");
    let model_ref = ModelRef {
        provider: ProviderId::Groq,
        capability: None,
        model: "openai/gpt-oss-120b".into(),
        raw: "groq:openai/gpt-oss-120b".into(),
    };
    let options = ChatOptions {
        prompt_cache_key: Some("session-abc".into()),
        ..Default::default()
    };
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
    let req = OpenAiCompatProvider::new(ProviderId::Groq).build_chat_request(&ctx);
    assert!(req.body.get("prompt_cache_key").is_none());
}

#[test]
fn openrouter_chat_request_asks_for_usage_details() {
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::OpenRouter, "or-test");
    let model_ref = ModelRef {
        provider: ProviderId::OpenRouter,
        capability: None,
        model: "deepseek/deepseek-v4.1-flash".into(),
        raw: "openrouter:deepseek/deepseek-v4.1-flash".into(),
    };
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
    let req = OpenAiCompatProvider::new(ProviderId::OpenRouter).build_chat_request(&ctx);
    assert_eq!(req.body.pointer("/usage/include"), Some(&json!(true)));
}

#[test]
fn groq_supports_previous_response_id_is_false() {
    let provider = OpenAiCompatProvider::new(ProviderId::Groq);
    assert!(!provider.supports_previous_response_id());
}

#[test]
fn xai_and_openai_support_previous_response_id() {
    assert!(OpenAiCompatProvider::new(ProviderId::Xai).supports_previous_response_id());
    assert!(OpenAiCompatProvider::new(ProviderId::OpenAi).supports_previous_response_id());
}

#[test]
fn xai_responses_request_sets_conv_id_header() {
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::Xai, "xai-test");
    let model_ref = ModelRef {
        provider: ProviderId::Xai,
        capability: None,
        model: "grok-4.5".into(),
        raw: "xai:grok-4.5".into(),
    };
    let options = ChatOptions {
        prompt_cache_key: Some("session-abc".into()),
        ..Default::default()
    };
    let body = json!({
        "model": "xai:grok-4.5",
        "input": "hi",
        "prompt_cache_key": "session-abc"
    });
    let ctx = ProviderResponsesContext {
        model_ref: &model_ref,
        credentials: &creds,
        body: &body,
        messages: &[ChatMessage::text("user", "hi")],
        tools: None,
        stream: false,
        options: &options,
    };
    let req = OpenAiCompatProvider::new(ProviderId::Xai).build_responses_request(&ctx);
    assert!(req.url.ends_with("/v1/responses"));
    assert!(
        req.headers
            .iter()
            .any(|(k, v)| k == "x-grok-conv-id" && v == "session-abc")
    );
    assert_eq!(
        req.body.get("model").and_then(|v| v.as_str()),
        Some("grok-4.5")
    );
}

#[test]
fn responses_request_uses_bare_model_not_prefix() {
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::Groq, "gsk-test");
    let model_ref = ModelRef {
        provider: ProviderId::Groq,
        capability: None,
        model: "llama-3.3-70b-versatile".into(),
        raw: "groq:llama-3.3-70b-versatile".into(),
    };
    let options = ChatOptions::default();
    let body = json!({"model": "groq:llama-3.3-70b-versatile", "input": "hi"});
    let ctx = ProviderResponsesContext {
        model_ref: &model_ref,
        credentials: &creds,
        body: &body,
        messages: &[ChatMessage::text("user", "hi")],
        tools: None,
        stream: false,
        options: &options,
    };
    let req = OpenAiCompatProvider::new(ProviderId::Groq).build_responses_request(&ctx);
    assert_eq!(
        req.body.get("model").and_then(|v| v.as_str()),
        Some("llama-3.3-70b-versatile")
    );
}

fn runinfra_chat_ctx<'a>(
    creds: &'a ProviderCredentials,
    model_ref: &'a ModelRef,
    messages: &'a [ChatMessage],
    options: &'a ChatOptions,
) -> ProviderRequestContext<'a> {
    ProviderRequestContext {
        model_ref,
        credentials: creds,
        messages,
        tools: None,
        chat_tools: None,
        chat_tools_raw: None,
        stream: false,
        options,
    }
}

#[test]
fn runinfra_chat_request_sets_client_request_id_and_max_tokens() {
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::RunInfra, "ri-test");
    let model_ref = ModelRef {
        provider: ProviderId::RunInfra,
        capability: None,
        model: "deepseek-v4-flash".into(),
        raw: "runinfra:deepseek-v4-flash".into(),
    };
    let options = ChatOptions {
        max_completion_tokens: Some(16384),
        reasoning_effort: Some("max".into()),
        request_id: Some("req-123".into()),
        ..Default::default()
    };
    let messages = [ChatMessage::text("user", "Hello")];
    let req = OpenAiCompatProvider::new(ProviderId::RunInfra)
        .build_chat_request(&runinfra_chat_ctx(&creds, &model_ref, &messages, &options));
    assert!(req.url.ends_with("/v1/chat/completions"));
    assert!(
        req.headers
            .iter()
            .any(|(k, v)| k == "X-Client-Request-Id" && v == "req-123")
    );
    assert_eq!(
        req.body.get("max_tokens").and_then(|v| v.as_u64()),
        Some(16384)
    );
    assert!(req.body.get("max_completion_tokens").is_none());
    assert_eq!(
        req.body.get("reasoning_effort").and_then(|v| v.as_str()),
        Some("max")
    );
    assert_eq!(
        req.body.get("model").and_then(|v| v.as_str()),
        Some("deepseek-v4-flash")
    );
}

#[test]
fn runinfra_generates_client_request_id_when_missing() {
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::RunInfra, "ri-test");
    let model_ref = ModelRef {
        provider: ProviderId::RunInfra,
        capability: None,
        model: "deepseek-v4-flash".into(),
        raw: "runinfra:deepseek-v4-flash".into(),
    };
    let options = ChatOptions::default();
    let messages = [ChatMessage::text("user", "Hello")];
    let req = OpenAiCompatProvider::new(ProviderId::RunInfra)
        .build_chat_request(&runinfra_chat_ctx(&creds, &model_ref, &messages, &options));
    let header = req
        .headers
        .iter()
        .find(|(k, _)| k == "X-Client-Request-Id")
        .map(|(_, v)| v.as_str());
    assert!(header.is_some_and(|v| !v.is_empty()));
}

fn openai_chat_ctx<'a>(
    creds: &'a ProviderCredentials,
    model_ref: &'a ModelRef,
    messages: &'a [ChatMessage],
    options: &'a ChatOptions,
) -> ProviderRequestContext<'a> {
    ProviderRequestContext {
        model_ref,
        credentials: creds,
        messages,
        tools: None,
        chat_tools: None,
        chat_tools_raw: None,
        stream: false,
        options,
    }
}

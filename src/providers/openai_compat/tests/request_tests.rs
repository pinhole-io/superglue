use super::*;

#[test]
fn vercel_chat_request_uses_openai_compat_and_bare_model() {
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::Vercel, "vck-test");
    let model_ref = ModelRef {
        provider: ProviderId::Vercel,
        capability: None,
        model: "anthropic/claude-opus-5".into(),
        raw: "vercel:anthropic/claude-opus-5".into(),
    };
    let options = ChatOptions {
        max_completion_tokens: Some(4096),
        reasoning_effort: Some("medium".into()),
        ..Default::default()
    };
    let messages = [ChatMessage::text("user", "Hello")];
    let req =
        OpenAiCompatProvider::new(ProviderId::Vercel).build_chat_request(&ProviderRequestContext {
            model_ref: &model_ref,
            credentials: &creds,
            messages: &messages,
            tools: None,
            chat_tools: None,
            chat_tools_raw: None,
            stream: false,
            options: &options,
        });
    assert_eq!(req.url, "https://ai-gateway.vercel.sh/v1/chat/completions");
    assert!(
        req.headers
            .iter()
            .any(|(k, v)| k == "Authorization" && v == "Bearer vck-test")
    );
    assert!(!req.headers.iter().any(|(k, _)| k == "X-Client-Request-Id"));
    assert_eq!(
        req.body
            .get("max_completion_tokens")
            .and_then(|v| v.as_u64()),
        Some(4096)
    );
    assert!(req.body.get("max_tokens").is_none());
    assert_eq!(
        req.body.get("reasoning_effort").and_then(|v| v.as_str()),
        Some("medium")
    );
    assert_eq!(
        req.body.get("model").and_then(|v| v.as_str()),
        Some("anthropic/claude-opus-5")
    );
}

#[test]
fn bedrock_chat_request_uses_openai_runtime_and_keeps_model_colon() {
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::Bedrock, "bedrock-test");
    let model_ref = ModelRef {
        provider: ProviderId::Bedrock,
        capability: None,
        model: "openai.gpt-oss-120b-1:0".into(),
        raw: "bedrock:openai.gpt-oss-120b-1:0".into(),
    };
    let options = ChatOptions {
        max_completion_tokens: Some(128),
        reasoning_effort: Some("low".into()),
        ..Default::default()
    };
    let messages = [ChatMessage::text("user", "Hello")];
    let req = OpenAiCompatProvider::new(ProviderId::Bedrock).build_chat_request(
        &ProviderRequestContext {
            model_ref: &model_ref,
            credentials: &creds,
            messages: &messages,
            tools: None,
            chat_tools: None,
            chat_tools_raw: None,
            stream: false,
            options: &options,
        },
    );
    assert_eq!(
        req.url,
        "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1/chat/completions"
    );
    assert!(
        req.headers
            .iter()
            .any(|(k, v)| k == "Authorization" && v == "Bearer bedrock-test")
    );
    assert_eq!(
        req.body
            .get("max_completion_tokens")
            .and_then(|v| v.as_u64()),
        Some(128)
    );
    assert_eq!(
        req.body.get("reasoning_effort").and_then(|v| v.as_str()),
        Some("low")
    );
    assert_eq!(
        req.body.get("model").and_then(|v| v.as_str()),
        Some("openai.gpt-oss-120b-1:0")
    );

    let body = json!({"model": "bedrock:openai.gpt-oss-120b-1:0", "input": "hi"});
    let responses = OpenAiCompatProvider::new(ProviderId::Bedrock).build_responses_request(
        &ProviderResponsesContext {
            model_ref: &model_ref,
            credentials: &creds,
            body: &body,
            messages: &messages,
            tools: None,
            stream: false,
            options: &options,
        },
    );
    assert_eq!(
        responses.url,
        "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1/responses"
    );
    assert_eq!(
        responses.body.get("model").and_then(|v| v.as_str()),
        Some("openai.gpt-oss-120b-1:0")
    );
}

#[test]
fn gpt5_chat_request_omits_temperature() {
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::OpenAi, "sk-test");
    let model_ref = ModelRef {
        provider: ProviderId::OpenAi,
        capability: None,
        model: "gpt-5.6-luna".into(),
        raw: "openai:gpt-5.6-luna".into(),
    };
    let options = ChatOptions {
        temperature: Some(0.0),
        top_p: Some(0.9),
        presence_penalty: Some(0.1),
        frequency_penalty: Some(0.1),
        ..Default::default()
    };
    let messages = [ChatMessage::text("user", "hi")];
    let req = OpenAiCompatProvider::new(ProviderId::OpenAi)
        .build_chat_request(&openai_chat_ctx(&creds, &model_ref, &messages, &options));
    assert!(req.body.get("temperature").is_none());
    assert!(req.body.get("top_p").is_none());
    assert!(req.body.get("presence_penalty").is_none());
    assert!(req.body.get("frequency_penalty").is_none());
}

#[test]
fn gpt4o_chat_request_keeps_temperature() {
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::OpenAi, "sk-test");
    let model_ref = ModelRef {
        provider: ProviderId::OpenAi,
        capability: None,
        model: "gpt-4o".into(),
        raw: "openai:gpt-4o".into(),
    };
    let options = ChatOptions {
        temperature: Some(0.0),
        ..Default::default()
    };
    let messages = [ChatMessage::text("user", "hi")];
    let req = OpenAiCompatProvider::new(ProviderId::OpenAi)
        .build_chat_request(&openai_chat_ctx(&creds, &model_ref, &messages, &options));
    assert_eq!(
        req.body.get("temperature").and_then(|v| v.as_f64()),
        Some(0.0)
    );
}

#[test]
fn chat_request_bytes_flattens_extra_json_without_duplicate_keys() {
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::OpenAi, "sk-test");
    let model_ref = ModelRef {
        provider: ProviderId::OpenAi,
        capability: None,
        model: "gpt-4o".into(),
        raw: "openai:gpt-4o".into(),
    };
    let options = ChatOptions {
        temperature: Some(0.2),
        extra_json: Some(json!({"temperature": 0.9, "custom_flag": true})),
        ..Default::default()
    };
    let messages = [ChatMessage::text("user", "hi")];
    let req = OpenAiCompatProvider::new(ProviderId::OpenAi)
        .build_chat_request_bytes(&openai_chat_ctx(&creds, &model_ref, &messages, &options));
    let raw = std::str::from_utf8(&req.body).or_fail();
    assert_eq!(raw.matches("\"temperature\"").count(), 1);
    let parsed: Value = serde_json::from_slice(&req.body).or_fail();
    assert_eq!(parsed["temperature"].as_f64(), Some(0.9));
    assert_eq!(parsed["custom_flag"].as_bool(), Some(true));
}

#[test]
fn responses_request_bytes_strips_disallowed_fields_and_flattens_extra_json() {
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::Groq, "gsk-test");
    let model_ref = ModelRef {
        provider: ProviderId::Groq,
        capability: None,
        model: "llama-3.3-70b-versatile".into(),
        raw: "groq:llama-3.3-70b-versatile".into(),
    };
    let options = ChatOptions {
        extra_json: Some(json!({"store": true, "top_k": 40})),
        ..Default::default()
    };
    let input = crate::responses::ResponseInput::Text("hi".into());
    let messages = [ChatMessage::text("user", "hi")];
    let req = OpenAiCompatProvider::new(ProviderId::Groq).build_responses_request_bytes(
        &ProviderResponsesBytesContext {
            model_ref: &model_ref,
            credentials: &creds,
            body: ProviderResponsesBody::Structured(
                crate::providers::adapter::ResponseRequestSpec {
                    input: &input,
                    instructions: Some("be concise"),
                    tools: None,
                    previous_response_id: Some("resp_1"),
                    tool_choice: None,
                    reasoning: None,
                    prompt_cache_key: Some("cache_1"),
                },
            ),
            messages: &messages,
            tools: None,
            stream: true,
            options: &options,
        },
    );
    let parsed: Value = serde_json::from_slice(&req.body).or_fail();
    assert_eq!(parsed["model"].as_str(), Some("llama-3.3-70b-versatile"));
    assert_eq!(parsed["stream"].as_bool(), Some(true));
    assert_eq!(parsed["top_k"].as_u64(), Some(40));
    assert!(parsed.get("previous_response_id").is_none());
    assert!(parsed.get("store").is_none());
    assert!(parsed.get("prompt_cache_key").is_none());
}

#[test]
fn build_chat_request_bytes_uses_cached_tools_raw_and_parses_response_bytes() {
    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::OpenAi, "sk-test");
    let model_ref = ModelRef {
        provider: ProviderId::OpenAi,
        capability: None,
        model: "gpt-4o".into(),
        raw: "openai:gpt-4o".into(),
    };
    let specs = vec![crate::tools::ToolSpec {
        name: "echo".into(),
        description: Some("echo text".into()),
        parameters_schema: json!({"type": "object"}),
        static_tool: false,
    }];
    let active = crate::tools::ActiveToolSet::new(specs, crate::tools::ToolMode::Standard);
    let options = ChatOptions::default();
    let messages = [ChatMessage::text("user", "hi")];
    let provider = OpenAiCompatProvider::new(ProviderId::OpenAi);

    let ctx_raw = ProviderRequestContext {
        model_ref: &model_ref,
        credentials: &creds,
        messages: &messages,
        tools: active.specs_for_llm(),
        chat_tools: active.chat_tools_for_llm(),
        chat_tools_raw: active.chat_tools_raw_for_llm(),
        stream: false,
        options: &options,
    };
    let ctx_slice = ProviderRequestContext {
        chat_tools_raw: None,
        ..ctx_raw
    };
    let req_raw: Value =
        serde_json::from_slice(&provider.build_chat_request_bytes(&ctx_raw).body).or_fail();
    let req_slice: Value =
        serde_json::from_slice(&provider.build_chat_request_bytes(&ctx_slice).body).or_fail();
    assert_eq!(req_raw, req_slice);

    let resp_bytes = br#"{"id":"c1","choices":[{"index":0,"message":{"role":"assistant","content":"hi","reasoning_content":"thought"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#;
    let val: Value = serde_json::from_slice(resp_bytes).or_fail();
    let a = provider.parse_chat_response(&val).or_fail();
    let b = provider.parse_chat_response_bytes(resp_bytes).or_fail();
    assert_eq!(a.content, b.content);
    assert_eq!(a.finish_reason, b.finish_reason);
    assert_eq!(a.provider_blocks, b.provider_blocks);
}

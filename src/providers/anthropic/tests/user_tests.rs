use super::*;

#[test]
fn parse_responses_maps_tool_use_to_function_call() {
    let provider = AnthropicProvider::new();
    let json = json!({
        "content": [{
            "type": "tool_use",
            "id": "toolu_1",
            "name": "echo",
            "input": {"x": 1}
        }],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 10, "output_tokens": 5}
    });
    let normalized = provider.parse_responses_response(&json).or_fail();
    let output = normalized.output.as_array().or_fail_with("output array");
    assert_eq!(output.len(), 1);
    assert_eq!(output[0]["type"].as_str(), Some("function_call"));
    assert_eq!(output[0]["name"].as_str(), Some("echo"));
    assert_eq!(output[0]["call_id"].as_str(), Some("toolu_1"));
}

#[test]
fn adjacent_tool_and_user_messages_coalesce_with_tool_results_first() {
    use crate::openai::ImageUrl;

    let assistant_tool_use = ChatMessage {
        role: "assistant".into(),
        content: None,
        tool_calls: Some(vec![
            ToolCall {
                id: "toolu_1".into(),
                kind: "function".into(),
                function: FunctionCall {
                    name: "step_one".into(),
                    arguments: r#"{"a":1}"#.into(),
                },
            },
            ToolCall {
                id: "toolu_2".into(),
                kind: "function".into(),
                function: FunctionCall {
                    name: "step_two".into(),
                    arguments: r#"{"b":2}"#.into(),
                },
            },
        ]),
        tool_call_id: None,
        name: None,
        refusal: None,
        provider_blocks: None,
    };
    let tool_one = ChatMessage {
        role: "tool".into(),
        content: Some(MessageContent::Text(r#"{"ok":true,"step":1}"#.into())),
        tool_calls: None,
        tool_call_id: Some("toolu_1".into()),
        name: Some("step_one".into()),
        refusal: None,
        provider_blocks: None,
    };
    let tool_two = ChatMessage {
        role: "tool".into(),
        content: Some(MessageContent::Text(r#"{"ok":true,"step":2}"#.into())),
        tool_calls: None,
        tool_call_id: Some("toolu_2".into()),
        name: Some("step_two".into()),
        refusal: None,
        provider_blocks: None,
    };
    let boundary_user = ChatMessage {
        role: "user".into(),
        content: Some(MessageContent::Parts(vec![
            ContentPart::Text {
                text: "screenshot after tools".into(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "https://example.com/screen.png".into(),
                    detail: None,
                },
            },
        ])),
        tool_calls: None,
        tool_call_id: None,
        name: None,
        refusal: None,
        provider_blocks: None,
    };

    let (_, mapped) = map_messages(&[
        ChatMessage::text("user", "start"),
        assistant_tool_use,
        tool_one,
        tool_two,
        boundary_user,
    ]);

    assert_eq!(
        mapped.len(),
        3,
        "adjacent tool and user messages must coalesce into one user entry: {mapped:?}"
    );
    assert_eq!(mapped[0]["role"].as_str(), Some("user"));
    assert_eq!(mapped[1]["role"].as_str(), Some("assistant"));
    assert_eq!(mapped[2]["role"].as_str(), Some("user"));

    let blocks = mapped[2]["content"]
        .as_array()
        .or_fail_with("merged user content array");
    assert_eq!(blocks.len(), 4);
    assert_eq!(blocks[0]["type"].as_str(), Some("tool_result"));
    assert_eq!(blocks[0]["tool_use_id"].as_str(), Some("toolu_1"));
    assert_eq!(blocks[1]["type"].as_str(), Some("tool_result"));
    assert_eq!(blocks[1]["tool_use_id"].as_str(), Some("toolu_2"));
    assert_eq!(blocks[2]["type"].as_str(), Some("text"));
    assert_eq!(blocks[2]["text"].as_str(), Some("screenshot after tools"));
    assert_eq!(blocks[3]["type"].as_str(), Some("image"));
}

#[test]
fn user_before_tool_still_orders_tool_result_first_and_coalesces_consecutive_users() {
    let assistant_tool_use = ChatMessage {
        role: "assistant".into(),
        content: None,
        tool_calls: Some(vec![ToolCall {
            id: "toolu_1".into(),
            kind: "function".into(),
            function: FunctionCall {
                name: "echo".into(),
                arguments: "{}".into(),
            },
        }]),
        tool_call_id: None,
        name: None,
        refusal: None,
        provider_blocks: None,
    };
    let tool_msg = ChatMessage {
        role: "tool".into(),
        content: Some(MessageContent::Text("done".into())),
        tool_calls: None,
        tool_call_id: Some("toolu_1".into()),
        name: Some("echo".into()),
        refusal: None,
        provider_blocks: None,
    };

    let (_, mapped) = map_messages(&[
        ChatMessage::text("user", "first"),
        ChatMessage::text("user", "second"),
        assistant_tool_use,
        ChatMessage::text("user", "note"),
        tool_msg,
    ]);

    assert_eq!(mapped.len(), 3);
    let first_blocks = mapped[0]["content"]
        .as_array()
        .or_fail_with("coalesced initial user blocks");
    assert_eq!(first_blocks.len(), 2);
    assert_eq!(first_blocks[0]["text"].as_str(), Some("first"));
    assert_eq!(first_blocks[1]["text"].as_str(), Some("second"));

    let last_blocks = mapped[2]["content"]
        .as_array()
        .or_fail_with("coalesced tool+user blocks");
    assert_eq!(last_blocks.len(), 2);
    assert_eq!(last_blocks[0]["type"].as_str(), Some("tool_result"));
    assert_eq!(last_blocks[0]["tool_use_id"].as_str(), Some("toolu_1"));
    assert_eq!(last_blocks[1]["type"].as_str(), Some("text"));
    assert_eq!(last_blocks[1]["text"].as_str(), Some("note"));
}

#[test]
fn user_image_data_url_maps_to_base64_and_http_urls_keep_url_source() {
    use crate::openai::ImageUrl;

    let msg = ChatMessage {
        role: "user".into(),
        content: Some(MessageContent::Parts(vec![
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "data:image/png;base64,aW1hZ2U=".into(),
                    detail: None,
                },
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "https://example.com/photo.jpg".into(),
                    detail: None,
                },
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "http://example.com/plain.png".into(),
                    detail: None,
                },
            },
        ])),
        tool_calls: None,
        tool_call_id: None,
        name: None,
        refusal: None,
        provider_blocks: None,
    };

    let content = map_user_content(&msg);
    let blocks = content.as_array().or_fail_with("multipart blocks");
    assert_eq!(blocks.len(), 3);
    assert_eq!(
        blocks[0],
        json!({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": "aW1hZ2U=",
            }
        })
    );
    assert_eq!(
        blocks[1],
        json!({
            "type": "image",
            "source": {
                "type": "url",
                "url": "https://example.com/photo.jpg",
            }
        })
    );
    assert_eq!(
        blocks[2],
        json!({
            "type": "image",
            "source": {
                "type": "url",
                "url": "http://example.com/plain.png",
            }
        })
    );
}

#[test]
fn build_chat_request_bytes_matches_build_chat_request() {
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
        temperature: Some(0.5),
        reasoning_effort: Some("medium".into()),
        extra_json: Some(json!({"metadata": {"user_id": "u1"}})),
        ..Default::default()
    };
    let specs = vec![ToolSpec {
        name: "echo".into(),
        description: Some("echo text".into()),
        parameters_schema: json!({"type": "object"}),
        static_tool: false,
    }];
    let messages = vec![
        ChatMessage::text("user", "hi"),
        ChatMessage {
            role: "assistant".into(),
            content: Some(MessageContent::Text("calling".into())),
            tool_calls: Some(vec![ToolCall {
                id: "call_1".into(),
                kind: "function".into(),
                function: FunctionCall {
                    name: "echo".into(),
                    arguments: r#"{"text":"hi"}"#.into(),
                },
            }]),
            tool_call_id: None,
            name: None,
            refusal: None,
            provider_blocks: None,
        },
        ChatMessage {
            role: "tool".into(),
            content: Some(MessageContent::Text("ok".into())),
            tool_calls: None,
            tool_call_id: Some("call_1".into()),
            name: None,
            refusal: None,
            provider_blocks: None,
        },
    ];
    let ctx = ProviderRequestContext {
        model_ref: &model_ref,
        credentials: &creds,
        messages: &messages,
        tools: Some(&specs),
        chat_tools: None,
        chat_tools_raw: None,
        stream: true,
        options: &options,
    };
    let provider = AnthropicProvider::new();
    let req = provider.build_chat_request(&ctx);
    let req_bytes = provider.build_chat_request_bytes(&ctx);
    let parsed: Value = serde_json::from_slice(&req_bytes.body).or_fail();
    assert_eq!(parsed, req.body);
}

#[test]
fn parse_chat_response_bytes_matches_parse_chat_response() {
    let raw = br#"{"id":"m1","content":[{"type":"thinking","thinking":"hmm","signature":"sig1"},{"type":"text","text":"done"}],"stop_reason":"end_turn","usage":{"input_tokens":10,"output_tokens":5,"cache_read_input_tokens":4}}"#;
    let val: Value = serde_json::from_slice(raw).or_fail();
    let provider = AnthropicProvider::new();
    let a = provider.parse_chat_response(&val).or_fail();
    let b = provider.parse_chat_response_bytes(raw).or_fail();
    assert_eq!(a.content, b.content);
    assert_eq!(a.finish_reason, b.finish_reason);
    assert_eq!(a.stop_reason, b.stop_reason);
    assert_eq!(a.provider_blocks, b.provider_blocks);
}

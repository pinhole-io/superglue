use super::*;

#[test]
fn extract_sse_error_message_from_response_failed() {
    let v = json!({
        "type": "response.failed",
        "response": {
            "id": "resp_fail",
            "status": "failed",
            "error": {
                "code": "invalid_request_error",
                "message": "context length exceeded"
            }
        }
    });
    assert_eq!(
        extract_sse_error_message(&v),
        Some("invalid_request_error: context length exceeded".to_string())
    );
}

#[tokio::test]
async fn response_failed_sets_stream_error_on_round_state() {
    let v = json!({
        "type": "response.failed",
        "response": {
            "id": "resp_fail",
            "status": "failed",
            "error": {
                "code": "server_error",
                "message": "Internal server error"
            }
        }
    });
    let mut round_state = ResponsesStreamRound::default();

    apply_responses_stream_event(ApplyResponsesStreamEvent {
        v: &v,
        event_type: "response.failed",
        round_state: &mut round_state,
        on_delta: &mut |_delta| {},
        on_reasoning_delta: &mut |_reasoning| {},
        status_emitter: None,
        request_id: "req-1",
        round: 1,
        model: "gpt-test",
    })
    .await;

    assert_eq!(
        round_state.stream_error,
        Some("server_error: Internal server error".to_string())
    );
    assert_eq!(round_state.response_id, "resp_fail");
}

#[test]
fn responses_stall_retry_before_first_token() {
    let err = ChatError::Api("error decoding response body".into());
    let empty = ResponsesStreamRound::default();
    assert!(should_retry_responses_stalled_round(&err, 0, &empty));
    assert!(should_retry_responses_stalled_round(&err, 1, &empty));
}

#[test]
fn responses_stall_retry_respects_max_attempts() {
    let err = ChatError::Api("error decoding response body".into());
    let empty = ResponsesStreamRound::default();
    assert!(!should_retry_responses_stalled_round(&err, 2, &empty));
}

#[test]
fn responses_stall_retry_skips_after_tokens_or_tools() {
    let err = ChatError::Api("error decoding response body".into());
    let with_content = ResponsesStreamRound {
        content: "hello".into(),
        ..ResponsesStreamRound::default()
    };
    assert!(!should_retry_responses_stalled_round(
        &err,
        0,
        &with_content
    ));

    let with_reasoning = ResponsesStreamRound {
        reasoning: "thinking".into(),
        ..ResponsesStreamRound::default()
    };
    assert!(!should_retry_responses_stalled_round(
        &err,
        0,
        &with_reasoning
    ));

    let with_tools = ResponsesStreamRound {
        function_calls: vec![StreamedFunctionCall {
            call_id: "call_1".into(),
            name: "read".into(),
            arguments: "{}".into(),
        }],
        ..ResponsesStreamRound::default()
    };
    assert!(!should_retry_responses_stalled_round(&err, 0, &with_tools));
    assert!(responses_round_tools_started(&with_tools));
    assert!(!responses_round_tools_started(
        &ResponsesStreamRound::default()
    ));
}

#[test]
fn responses_stall_retry_skips_non_transient_stream_error() {
    let err = ChatError::Api("server_error: Internal server error".into());
    let empty = ResponsesStreamRound::default();
    assert!(!should_retry_responses_stalled_round(&err, 0, &empty));

    let gateway = ChatError::Http(crate::http::Error::Unsuccessful {
        status: reqwest::StatusCode::BAD_GATEWAY,
        preview: "error code: 502".into(),
        len: 16,
        retry_after: None,
    });
    assert!(!should_retry_responses_stalled_round(&gateway, 0, &empty));
}

#[test]
fn resolved_image_parts_map_to_response_input() {
    let mut store = ImageStore::default();
    let hash = store.insert_from_bytes("horse.png", b"\x89PNG\r\n\x1a\n");
    let messages = vec![ChatMessage {
        role: "user".into(),
        content: Some(resolve_message_content(
            &MessageContent::Parts(vec![
                ContentPart::Text {
                    text: "what is this?".into(),
                },
                ContentPart::ImageRef {
                    hash,
                    filename: Some("horse.png".into()),
                },
            ]),
            &store,
        )),
        tool_calls: None,
        tool_call_id: None,
        name: None,
        refusal: None,
        provider_blocks: None,
    }];
    let ResponseInput::Items(items) = chat_messages_to_response_input(&messages) else {
        panic!("expected items");
    };
    let ResponseInputItem::Message { content, .. } = &items[0] else {
        panic!("expected message");
    };
    let arr = content.as_array().or_fail_with("multipart content");
    assert!(
        arr.iter()
            .any(|p| p.get("type").and_then(|v| v.as_str()) == Some("input_image"))
    );
}

#[test]
fn chat_messages_to_response_input_maps_user_image_parts() {
    let messages = vec![ChatMessage {
        role: "user".into(),
        content: Some(MessageContent::Parts(vec![
            ContentPart::Text {
                text: "what is this?".into(),
            },
            ContentPart::ImageUrl {
                image_url: crate::openai::ImageUrl {
                    url: "data:image/png;base64,abc".into(),
                    detail: None,
                },
            },
        ])),
        tool_calls: None,
        tool_call_id: None,
        name: None,
        refusal: None,
        provider_blocks: None,
    }];
    let ResponseInput::Items(items) = chat_messages_to_response_input(&messages) else {
        panic!("expected items");
    };
    assert_eq!(items.len(), 1);
    let ResponseInputItem::Message { role, content } = &items[0] else {
        panic!("expected message");
    };
    assert_eq!(role, "user");
    let arr = content.as_array().or_fail_with("multipart content");
    assert_eq!(arr.len(), 2);
    assert_eq!(arr[0]["type"], "input_text");
    assert_eq!(arr[1]["type"], "input_image");
    assert_eq!(arr[1]["image_url"], "data:image/png;base64,abc");
}

#[test]
fn chat_messages_to_response_input_maps_user_pdf_parts() {
    let messages = vec![ChatMessage {
        role: "user".into(),
        content: Some(MessageContent::Parts(vec![
            ContentPart::Text {
                text: "summarize".into(),
            },
            ContentPart::File {
                file: crate::openai::FileContent {
                    file_data: Some("data:application/pdf;base64,QQ==".into()),
                    file_id: None,
                    filename: Some("note.pdf".into()),
                },
            },
        ])),
        tool_calls: None,
        tool_call_id: None,
        name: None,
        refusal: None,
        provider_blocks: None,
    }];
    let ResponseInput::Items(items) = chat_messages_to_response_input(&messages) else {
        panic!("expected items");
    };
    let ResponseInputItem::Message { content, .. } = &items[0] else {
        panic!("expected message");
    };
    let arr = content.as_array().or_fail_with("multipart content");
    assert_eq!(arr[1]["type"], "input_file");
    assert_eq!(arr[1]["filename"], "note.pdf");
    assert_eq!(arr[1]["file_data"], "data:application/pdf;base64,QQ==");
}

#[test]
fn chat_messages_to_response_input_drops_orphan_tool_results() {
    let messages = vec![
        ChatMessage {
            role: "assistant".into(),
            content: None,
            tool_calls: Some(vec![ToolCall {
                id: "call_ok".into(),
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
        },
        ChatMessage {
            role: "tool".into(),
            content: Some(MessageContent::Text("ok".into())),
            tool_calls: None,
            tool_call_id: Some("call_ok".into()),
            name: Some("echo".into()),
            refusal: None,
            provider_blocks: None,
        },
        ChatMessage {
            role: "tool".into(),
            content: Some(MessageContent::Text("orphan".into())),
            tool_calls: None,
            tool_call_id: Some("call_missing".into()),
            name: Some("echo".into()),
            refusal: None,
            provider_blocks: None,
        },
    ];
    let ResponseInput::Items(items) = chat_messages_to_response_input(&messages) else {
        panic!("expected items");
    };
    let outputs: Vec<_> = items
        .iter()
        .filter_map(|i| match i {
            ResponseInputItem::FunctionCallOutput { call_id, .. } => Some(call_id.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(outputs, vec!["call_ok"]);
}

#[test]
fn next_response_input_requires_previous_response_id_to_chain() {
    let messages = vec![ChatMessage::text("user", "hi")];
    let tool_input = Some(vec![ResponseInputItem::FunctionCallOutput {
        call_id: "call_1".into(),
        output: "{}".into(),
    }]);
    let ResponseInput::Items(items) = next_response_input(&messages, &None, &tool_input) else {
        panic!("expected items");
    };
    assert!(
        items
            .iter()
            .all(|i| !matches!(i, ResponseInputItem::FunctionCallOutput { .. })),
        "orphan outputs must not be sent without previous_response_id"
    );

    let ResponseInput::Items(chained) =
        next_response_input(&messages, &Some("resp_1".into()), &tool_input)
    else {
        panic!("expected items");
    };
    assert!(matches!(
        chained.as_slice(),
        [ResponseInputItem::FunctionCallOutput { call_id, .. }] if call_id == "call_1"
    ));
}

#[test]
fn response_body_includes_previous_response_id_from_extra_json() {
    let options = ChatOptions {
        extra_json: Some(json!({"previous_response_id": "resp_tool"})),
        model: "mock".into(),
        ..Default::default()
    };
    let prev = initial_previous_response_id(&options);
    assert_eq!(prev.as_deref(), Some("resp_tool"));

    let req = ResponseCreateRequest {
        model: options.model.clone(),
        input: ResponseInput::Text("continue".into()),
        instructions: None,
        tools: None,
        stream: None,
        previous_response_id: prev,
        tool_choice: None,
        reasoning: None,
        prompt_cache_key: None,
    };
    let mut body = serde_json::to_value(&req).or_fail();
    if let Some(extra) = &options.extra_json
        && let (Value::Object(b), Value::Object(e)) = (&mut body, extra)
    {
        for (k, v) in e {
            b.insert(k.clone(), v.clone());
        }
    }
    let provider =
        resolve_provider(&crate::providers::parse_model_ref("mock")).or_fail_with("openai compat");
    shape_responses_body(&mut body, provider.as_ref());
    assert_eq!(
        body.get("previous_response_id").and_then(|v| v.as_str()),
        Some("resp_tool")
    );
}

#[test]
fn usage_from_response_json_reads_cached_tokens() {
    let usage = usage_from_response_json(&json!({
        "input_tokens": 120,
        "output_tokens": 10,
        "total_tokens": 130,
        "input_tokens_details": { "cached_tokens": 90 }
    }));
    assert_eq!(usage.prompt_tokens, 120);
    assert_eq!(usage.cached_tokens, Some(90));
}

#[test]
fn shape_responses_body_strips_prev_id_for_groq() {
    let mut body = json!({
        "model": "groq:llama",
        "previous_response_id": "resp_1",
        "store": true,
        "prompt_cache_key": "key"
    });
    let provider = resolve_provider(&crate::providers::parse_model_ref("groq:llama"))
        .or_fail_with("groq is chat");
    shape_responses_body(&mut body, provider.as_ref());
    assert!(body.get("previous_response_id").is_none());
    assert!(body.get("store").is_none());
    assert!(body.get("prompt_cache_key").is_none());
}

#[test]
fn shape_responses_body_strips_prompt_cache_key_for_anthropic() {
    let mut body = json!({
        "model": "anthropic:claude",
        "prompt_cache_key": "key"
    });
    let provider = resolve_provider(&crate::providers::parse_model_ref(
        "anthropic:claude-sonnet-4",
    ))
    .or_fail_with("anthropic is chat");
    shape_responses_body(&mut body, provider.as_ref());
    assert!(body.get("prompt_cache_key").is_none());
}

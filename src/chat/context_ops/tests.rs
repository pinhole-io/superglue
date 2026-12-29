use super::*;
use crate::fixture::Fixture as _;
use crate::openai::{FunctionCall, ToolCall};

fn tool_round() -> Vec<ChatMessage> {
    vec![
        ChatMessage {
            role: "assistant".into(),
            content: None,
            tool_calls: Some(vec![ToolCall {
                id: "call_1".into(),
                kind: "function".into(),
                function: FunctionCall {
                    name: "grep".into(),
                    arguments: r#"{"pattern":"needle"}"#.into(),
                },
            }]),
            tool_call_id: None,
            name: None,
            refusal: None,
            provider_blocks: None,
        },
        ChatMessage {
            role: "tool".into(),
            content: Some(MessageContent::Text(r#"{"count":1}"#.into())),
            tool_calls: None,
            tool_call_id: Some("call_1".into()),
            name: Some("grep".into()),
            refusal: None,
            provider_blocks: None,
        },
    ]
}

#[test]
fn preserves_unprofitable_tool_round_and_appends_context_block() {
    let provider = ContextBlockProvider::new(|| "[Notepad index]\nentry-1".into());
    let mut messages = tool_round();

    condense_tool_round(&mut messages, false, Some(&provider), None);

    let text = messages
        .last()
        .or_fail()
        .content
        .as_ref()
        .or_fail()
        .as_text()
        .or_fail();
    assert!(text.contains("[Notepad index]\nentry-1"));
    assert!(messages.iter().any(|message| {
        message
            .tool_calls
            .as_ref()
            .is_some_and(|calls| calls[0].function.name == "grep")
    }));
}

#[test]
fn does_not_append_empty_context_block() {
    let provider = ContextBlockProvider::new(String::new);
    let mut messages = tool_round();

    condense_tool_round(&mut messages, false, Some(&provider), None);

    let text = messages
        .last()
        .or_fail()
        .content
        .as_ref()
        .or_fail()
        .as_text()
        .or_fail();
    assert!(!text.contains("Notepad index"));
}

#[test]
fn tiny_condense_savings_are_rejected() {
    let chars_before = 208_085;
    let chars_after = 208_082;
    assert!(!condense_saves_enough(chars_before, chars_after));
    assert!(condense_saves_enough(chars_before, chars_before - 256));
}

#[test]
fn message_count_alone_does_not_trigger_summarization() {
    let config = SummarizeContextConfig {
        enabled: true,
        threshold: 3,
        keep_recent: 2,
        max_chars: 10_000,
        ..SummarizeContextConfig::default()
    };
    let messages = (0..20)
        .map(|index| ChatMessage::text("user", format!("small tool round {index}")))
        .collect::<Vec<_>>();

    assert!(!should_summarize(&messages, &config, None));
}

#[test]
fn oversized_history_triggers_summarization() {
    let config = SummarizeContextConfig {
        enabled: true,
        threshold: 3,
        keep_recent: 2,
        max_chars: 100,
        ..SummarizeContextConfig::default()
    };
    let messages = (0..5)
        .map(|index| ChatMessage::text("user", format!("large result {index} {}", "x".repeat(50))))
        .collect::<Vec<_>>();

    assert!(should_summarize(&messages, &config, None));
}

#[test]
fn measured_fill_below_window_percent_does_not_summarize() {
    let config = SummarizeContextConfig {
        enabled: true,
        threshold: 3,
        keep_recent: 2,
        max_chars: 100,
        context_window_tokens: Some(400_000),
        fill_percent: 70,
    };
    let messages = (0..8)
        .map(|index| ChatMessage::text("user", format!("large result {index} {}", "x".repeat(50))))
        .collect::<Vec<_>>();

    assert!(!should_summarize(&messages, &config, Some(84_000)));
    assert!(should_summarize(&messages, &config, Some(280_000)));
}

#[test]
fn summarize_split_never_starts_tail_on_orphan_tool() {
    let mut messages = vec![ChatMessage::text("user", "start")];
    messages.extend(tool_round());
    messages.push(ChatMessage::text("user", "next"));
    messages.push(ChatMessage::text("assistant", "ok"));
    let start = 0;
    let end = align_split_end(&messages, start, messages.len().saturating_sub(2));
    assert!(end > start);
    assert_ne!(messages[end].role, "tool");
}

#[test]
fn transcript_line_keeps_tool_calls_and_paths() {
    let assistant = &tool_round()[0];
    let tool = &tool_round()[1];
    let assistant_line = transcript_line(assistant);
    let tool_line = transcript_line(tool);
    assert!(assistant_line.contains("grep"));
    assert!(assistant_line.contains("needle"));
    assert!(tool_line.contains("grep"));
    assert!(tool_line.contains(r#"{"count":1}"#));
}

#[test]
fn exact_tool_content_survives_long_condensed_turn_under_budget() {
    let exact_old_string = "pub fn target() {\n    return_exact_bytes();\n}";
    let config = SummarizeContextConfig {
        enabled: true,
        threshold: 3,
        keep_recent: 12,
        max_chars: 100_000,
        ..SummarizeContextConfig::default()
    };
    let mut messages = (0..40)
        .map(|index| ChatMessage::text("user", format!("[Tool Results]\nround {index}")))
        .collect::<Vec<_>>();
    messages[8] = ChatMessage::text("user", format!("[Tool Results]\n{exact_old_string}"));

    assert!(!should_summarize(&messages, &config, None));
    assert!(
        messages
            .iter()
            .any(|message| message.content.as_ref().is_some_and(|content| {
                content
                    .as_text()
                    .is_some_and(|text| text.contains(exact_old_string))
            }))
    );
}

#[tokio::test]
async fn typesafe_route_selects_noul_yes_tools() {
    use crate::http::{ClientConfig, RetryPolicy};
    use crate::providers::ProviderId;
    use crate::tools::ToolSpec;
    use serde_json::json;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/systemone"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "jev-latest",
            "answers": {
                "read": { "type": "noul", "noul": 0.9 },
                "write": { "type": "noul", "noul": 0.1 }
            },
            "usage": { "input_tokens": 4, "output_tokens": 1 }
        })))
        .mount(&server)
        .await;

    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::TypeSafe, "ts-test");
    creds.insert_base_url(ProviderId::TypeSafe, server.uri());
    let http = HttpClient::new(ClientConfig {
        retry: RetryPolicy {
            max_retries: 0,
            ..RetryPolicy::default()
        },
        ..ClientConfig::default()
    })
    .or_fail_with("http");
    let specs = vec![
        ToolSpec::new("read", json!({})).with_description("Read a file"),
        ToolSpec::new("write", json!({})).with_description("Write a file"),
    ];
    let selected = resolve_tool_route(
        &http,
        &creds,
        "please read the file",
        &specs,
        "typesafe:jev-latest",
        &ChatOptions::default(),
        "req",
    )
    .await;
    assert_eq!(selected.len(), 1);
    assert_eq!(selected[0].name, "read");
}

#[test]
fn estimate_context_chars_counts_multipart_text_images_and_files() {
    use crate::openai::{ContentPart, FileContent, ImageUrl};

    let multipart = ChatMessage {
        role: "user".into(),
        content: Some(MessageContent::Parts(vec![
            ContentPart::Text {
                text: "hello world".into(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "data:image/png;base64,AAAA".into(),
                    detail: None,
                },
            },
            ContentPart::ImageRef {
                hash: "deadbeef".into(),
                filename: Some("shot.png".into()),
            },
            ContentPart::File {
                file: FileContent {
                    file_data: Some("BBBB".into()),
                    file_id: Some("file_123".into()),
                    filename: Some("doc.pdf".into()),
                },
            },
        ])),
        tool_calls: None,
        tool_call_id: None,
        name: None,
        refusal: None,
        provider_blocks: None,
    };

    let expected_parts_chars = "hello world".chars().count()
        + "data:image/png;base64,AAAA".chars().count()
        + "deadbeef".chars().count()
        + "shot.png".chars().count()
        + "BBBB".chars().count()
        + "file_123".chars().count()
        + "doc.pdf".chars().count();
    let expected_total = "user".chars().count() + 16 + expected_parts_chars;

    assert_eq!(estimate_context_chars(&[multipart]), expected_total);
}

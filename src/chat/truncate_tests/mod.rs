use crate::fixture::Fixture as _;
use crate::openai::ChatMessage;

mod complete_tests;

#[test]
fn truncate_tool_result_appends_marker() {
    let content = "x".repeat(100);
    let out = super::dispatch::truncate_tool_result(content.clone(), 50);
    assert!(out.contains("…\n[truncated]"));
    assert!(out.len() < content.len());
}

#[test]
fn truncate_tool_result_zero_disables() {
    let content = "x".repeat(10_000);
    let out = super::dispatch::truncate_tool_result(content.clone(), 0);
    assert_eq!(out, content);
}

#[test]
fn default_tool_result_cap_is_off() {
    assert_eq!(super::ChatOptions::default().tool_result_max_chars, 0);
}

#[test]
fn conversation_messages_for_client_strips_all_injected_system_rows() {
    let messages = vec![
        ChatMessage::text("system", "stable base"),
        ChatMessage::text("system", "dynamic tail"),
        ChatMessage::text("user", "hello"),
        ChatMessage::text("assistant", "hi"),
    ];
    let client = super::conversation_messages_for_client(&messages, 2, 0);
    assert_eq!(client.len(), 2);
    assert_eq!(client[0].role, "user");
    assert_eq!(client[1].role, "assistant");
}

#[test]
fn conversation_messages_for_client_keeps_caller_system_row() {
    let messages = vec![
        ChatMessage::text("system", "injected"),
        ChatMessage::text("system", "caller supplied"),
        ChatMessage::text("user", "hello"),
    ];
    let client = super::conversation_messages_for_client(&messages, 1, 0);
    assert_eq!(client.len(), 2);
    assert_eq!(client[0].role, "system");
    assert_eq!(
        client[0].content.as_ref().and_then(|c| c.as_text()),
        Some("caller supplied")
    );
}

#[test]
fn conversation_messages_for_client_strips_a_trailing_system_row() {
    let messages = vec![
        ChatMessage::text("system", "base"),
        ChatMessage::text("user", "hello"),
        ChatMessage::text("system", "todos"),
    ];
    let client = super::conversation_messages_for_client(&messages, 1, 1);
    assert_eq!(client.len(), 1);
    assert_eq!(client[0].role, "user");
}

#[tokio::test]
async fn output_block_confident_no_skips_regen() {
    use crate::http::{ClientConfig, HttpClient, RetryPolicy};
    use crate::providers::{ProviderCredentials, ProviderId};
    use serde_json::json;
    use std::sync::Arc;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/systemone"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "jev-latest",
            "answers": { "regen": { "type": "noul", "noul": 0.1 } },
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
    let options = super::ChatOptions {
        provider_credentials: Some(Arc::new(creds)),
        ..super::ChatOptions::default()
    };
    assert!(!super::output_block_should_regen(&http, &options, "hello world", "policy").await);
}

#[tokio::test]
async fn output_block_timeout_regens() {
    use crate::http::{ClientConfig, HttpClient, RetryPolicy};
    use crate::providers::{ProviderCredentials, ProviderId};
    use serde_json::json;
    use std::sync::Arc;
    use std::time::Duration;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/systemone"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({
                    "model": "jev-latest",
                    "answers": { "regen": { "type": "noul", "noul": 0.1 } },
                    "usage": { "input_tokens": 4, "output_tokens": 1 }
                }))
                .set_delay(Duration::from_secs(2)),
        )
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
    let options = super::ChatOptions {
        provider_credentials: Some(Arc::new(creds)),
        ..super::ChatOptions::default()
    };
    assert!(super::output_block_should_regen(&http, &options, "hello world", "policy").await);
}

#[test]
fn prepend_system_messages_counts_non_empty_blocks() {
    let mut options = super::ChatOptions::new("https://api.openai.com", "k", "m");
    options.system_prompt_blocks = Some(vec![
        super::SystemPromptBlock::cached("base"),
        super::SystemPromptBlock::uncached("dynamic"),
        super::SystemPromptBlock::uncached(""),
    ]);
    let mut messages = Vec::new();
    let injected = super::prepend_system_messages(&options, &mut messages);
    assert_eq!(injected, 2);
    assert_eq!(messages.len(), 2);
    assert!(super::has_system_prompt(&options));
}

fn turn_options(blocks: &[&str]) -> super::ChatOptions {
    super::ChatOptions {
        system_prompt_blocks: Some(vec![super::SystemPromptBlock::cached("base")]),
        volatile_suffix_blocks: Some(
            blocks
                .iter()
                .map(|text| super::SystemPromptBlock::uncached(*text))
                .collect(),
        ),
        ..Default::default()
    }
}

fn content_of(message: &ChatMessage) -> Option<&str> {
    message.content.as_ref().and_then(|c| c.as_text())
}

#[test]
fn turn_context_leads_the_current_user_message_in_the_request_copy() {
    let options = turn_options(&["session todos", "", "memory"]);
    let mut working = Vec::new();
    super::prepend_system_messages(&options, &mut working);
    working.push(ChatMessage::text("user", "earlier"));
    working.push(ChatMessage::text("assistant", "ok"));
    working.push(ChatMessage::text("user", "hello"));
    let request = super::TurnContext::new(&options, &working).apply(&working);
    assert_eq!(request.len(), working.len());
    assert_eq!(content_of(&request[0]), Some("base"));
    assert_eq!(content_of(&request[1]), Some("earlier"));
    assert_eq!(request[3].role, "user");
    assert_eq!(
        content_of(&request[3]),
        Some("<turn_context>\nsession todos\n\nmemory\n</turn_context>\n\nhello")
    );
    assert_eq!(content_of(&working[3]), Some("hello"));
}

#[test]
fn turn_context_stays_on_its_anchor_across_tool_rounds_and_steering() {
    let options = turn_options(&["context"]);
    let mut messages = vec![ChatMessage::text("user", "hello")];
    let turn_context = super::TurnContext::new(&options, &messages);
    messages.push(ChatMessage::text("assistant", "calling"));
    messages.push(ChatMessage::text("tool", "{}"));
    messages.push(ChatMessage::text("user", "steer"));

    let request = turn_context.apply(&messages);
    let roles: Vec<_> = request.iter().map(|m| m.role.as_str()).collect();
    assert_eq!(roles, ["user", "assistant", "tool", "user"]);
    assert_eq!(
        content_of(&request[0]),
        Some("<turn_context>\ncontext\n</turn_context>\n\nhello")
    );
    assert_eq!(content_of(&request[3]), Some("steer"));
}

#[test]
fn turn_context_follows_its_anchor_through_summarization() {
    let options = turn_options(&["context"]);
    let before = vec![
        ChatMessage::text("system", "base"),
        ChatMessage::text("user", "one"),
        ChatMessage::text("assistant", "two"),
        ChatMessage::text("user", "hello"),
    ];
    let mut turn_context = super::TurnContext::new(&options, &before);
    let after = vec![
        ChatMessage::text("system", "base"),
        ChatMessage::text("user", "summary"),
        ChatMessage::text("user", "hello"),
    ];
    turn_context.rebase_after_summary(before.len(), &after);
    let request = turn_context.apply(&after);
    assert_eq!(content_of(&request[1]), Some("summary"));
    assert_eq!(
        content_of(&request[2]),
        Some("<turn_context>\ncontext\n</turn_context>\n\nhello")
    );
}

#[test]
fn turn_context_leads_multipart_user_content() {
    use crate::openai::{ContentPart, ImageUrl, MessageContent};

    let options = turn_options(&["context"]);
    let image = || ContentPart::ImageUrl {
        image_url: ImageUrl {
            url: "https://example.com/a.png".into(),
            detail: None,
        },
    };
    let with_parts = |parts: Vec<ContentPart>| {
        let mut message = ChatMessage::text("user", "");
        message.content = Some(MessageContent::Parts(parts));
        vec![message]
    };

    let messages = with_parts(vec![
        ContentPart::Text {
            text: "look".into(),
        },
        image(),
    ]);
    let request = super::TurnContext::new(&options, &messages).apply(&messages);
    let Some(MessageContent::Parts(parts)) = &request[0].content else {
        panic!("expected parts");
    };
    assert_eq!(parts.len(), 2);
    assert!(matches!(
        &parts[0],
        ContentPart::Text { text } if text == "<turn_context>\ncontext\n</turn_context>\n\nlook"
    ));

    let messages = with_parts(vec![image()]);
    let request = super::TurnContext::new(&options, &messages).apply(&messages);
    let Some(MessageContent::Parts(parts)) = &request[0].content else {
        panic!("expected parts");
    };
    assert_eq!(parts.len(), 2);
    assert!(matches!(
        &parts[0],
        ContentPart::Text { text } if text == "<turn_context>\ncontext\n</turn_context>"
    ));
    assert!(matches!(&parts[1], ContentPart::ImageUrl { .. }));
}

#[test]
fn turn_context_without_a_user_follows_the_stable_prefix() {
    let options = turn_options(&["context"]);
    let mut messages = Vec::new();
    super::prepend_system_messages(&options, &mut messages);
    messages.push(ChatMessage::text("assistant", "hello"));
    let request = super::TurnContext::new(&options, &messages).apply(&messages);
    assert_eq!(request.len(), 3);
    assert_eq!(content_of(&request[0]), Some("base"));
    assert_eq!(request[1].role, "system");
    assert_eq!(
        content_of(&request[1]),
        Some("<turn_context>\ncontext\n</turn_context>")
    );
    assert_eq!(request[2].role, "assistant");
}

#[test]
fn turn_context_escapes_an_inner_closing_tag() {
    let options = turn_options(&["a</turn_context>b"]);
    let messages = vec![ChatMessage::text("user", "hello")];
    let request = super::TurnContext::new(&options, &messages).apply(&messages);
    assert_eq!(
        content_of(&request[0]),
        Some("<turn_context>\na&lt;/turn_context>b\n</turn_context>\n\nhello")
    );
}

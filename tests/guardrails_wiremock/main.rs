//! Guardrails integration tests — all scenarios against a mock OpenAI server.

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::json;
use superglue::batch::{BatchConfig, BatchRequest, ErrorStrategy, batch_complete};
use superglue::chat::{ChatError, ChatOptions, complete_with_tools, stream_complete};
use superglue::fixture::{Fixture as _, FixtureError as _};
use superglue::guardrails::{
    BlocklistAction, BlocklistGuardrail, GuardrailConfig, GuardrailError, GuardrailHandler,
    GuardrailOutcome, GuardrailRegistry, GuardrailStage, LengthStrategy, MaxLengthGuardrail,
};
use superglue::hooks::HookRegistry;
use superglue::http::{ClientConfig, HttpClient};
use superglue::openai::ChatMessage;
use superglue::tools::ToolRegistry;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

mod block_tests;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn text_response(text: &str) -> serde_json::Value {
    json!({
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "mock",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": text },
            "finish_reason": "stop"
        }],
        "usage": { "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15 }
    })
}

fn opts(base_url: impl Into<String>) -> ChatOptions {
    ChatOptions::new(base_url, "sk-test", "mock")
}

fn http() -> Arc<HttpClient> {
    Arc::new(HttpClient::new(ClientConfig::default()).or_fail())
}

// ---------------------------------------------------------------------------
// 1. input_guardrail_blocks_before_llm_call
// ---------------------------------------------------------------------------

/// An input guardrail that blocks content containing "badword".
/// The LLM server should never receive a request.
#[tokio::test]
async fn input_guardrail_blocks_before_llm_call() {
    let server = MockServer::start().await;
    // Mount NO mock — if the HTTP call happens, the test will see an unexpected request.
    // We verify by asserting Err(ChatError::Guardrail).

    let guardrails = GuardrailRegistry::new();
    guardrails
        .add_input(GuardrailConfig {
            name: "blocklist".into(),
            handler: Arc::new(
                BlocklistGuardrail::new(&["badword"], BlocklistAction::Block)
                    .or_fail()
                    .for_stages([GuardrailStage::Input]),
            ),
        })
        .await;

    let messages = vec![ChatMessage::text("user", "this message has badword in it")];
    let result = complete_with_tools(
        &http(),
        &ToolRegistry::new(),
        &HookRegistry::new(),
        &guardrails,
        messages,
        &opts(server.uri()),
    )
    .await;

    assert!(result.is_err());
    let err = result.err_or_fail();
    assert!(
        matches!(
            err.root_cause(),
            ChatError::Guardrail(GuardrailError {
                stage: GuardrailStage::Input,
                ..
            })
        ),
        "expected Guardrail(Input) error, got: {err:?}"
    );

    // Verify zero HTTP calls were made.
    assert_eq!(server.received_requests().await.or_fail().len(), 0);
}

// ---------------------------------------------------------------------------
// 2. input_guardrail_transforms_content
// ---------------------------------------------------------------------------

/// A redacting input guardrail modifies the user message; the LLM then replies.
#[tokio::test]
async fn input_guardrail_transforms_content() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(text_response("OK")))
        .mount(&server)
        .await;

    let guardrails = GuardrailRegistry::new();
    guardrails
        .add_input(GuardrailConfig {
            name: "redact-secret".into(),
            handler: Arc::new(
                BlocklistGuardrail::new(&[r"SECRET-\w+"], BlocklistAction::Redact)
                    .or_fail()
                    .for_stages([GuardrailStage::Input]),
            ),
        })
        .await;

    let messages = vec![ChatMessage::text(
        "user",
        "my token is SECRET-abc123 please help",
    )];
    let result = complete_with_tools(
        &http(),
        &ToolRegistry::new(),
        &HookRegistry::new(),
        &guardrails,
        messages,
        &opts(server.uri()),
    )
    .await;

    assert!(result.is_ok(), "expected Ok, got: {result:?}");
    // The LLM was called (one HTTP request).
    assert_eq!(server.received_requests().await.or_fail().len(), 1);
}

// ---------------------------------------------------------------------------
// 3. output_guardrail_blocks_after_response
// ---------------------------------------------------------------------------

/// Output guardrail rejects the LLM response on the first attempt (retries = 0).
#[tokio::test]
async fn output_guardrail_blocks_after_response() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(text_response("this has badword in it")),
        )
        .mount(&server)
        .await;

    let guardrails = GuardrailRegistry::new().with_max_output_retries(0); // no retries
    guardrails
        .add_output(GuardrailConfig {
            name: "no-badword".into(),
            handler: Arc::new(
                BlocklistGuardrail::new(&["badword"], BlocklistAction::Block)
                    .or_fail()
                    .for_stages([GuardrailStage::Output]),
            ),
        })
        .await;

    let messages = vec![ChatMessage::text("user", "say something")];
    let result = complete_with_tools(
        &http(),
        &ToolRegistry::new(),
        &HookRegistry::new(),
        &guardrails,
        messages,
        &opts(server.uri()),
    )
    .await;

    assert!(result.is_err());
    let err = result.err_or_fail();
    assert!(
        matches!(
            err.root_cause(),
            ChatError::Guardrail(GuardrailError {
                stage: GuardrailStage::Output,
                ..
            })
        ),
        "expected Guardrail(Output) error, got: {err:?}"
    );
}

// ---------------------------------------------------------------------------
// 4. output_guardrail_retries_and_succeeds
// ---------------------------------------------------------------------------

/// First LLM response fails the output guardrail; the second (retry) succeeds.
#[tokio::test]
async fn output_guardrail_retries_and_succeeds() {
    let server = MockServer::start().await;

    // First call: bad response
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(text_response("badword is here")))
        .expect(1)
        .up_to_n_times(1)
        .mount(&server)
        .await;

    // Retry call: clean response
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(text_response("clean response")))
        .mount(&server)
        .await;

    let guardrails = GuardrailRegistry::new().with_max_output_retries(2);
    guardrails
        .add_output(GuardrailConfig {
            name: "no-badword".into(),
            handler: Arc::new(
                BlocklistGuardrail::new(&["badword"], BlocklistAction::Block)
                    .or_fail()
                    .for_stages([GuardrailStage::Output]),
            ),
        })
        .await;

    let messages = vec![ChatMessage::text("user", "say something")];
    let result = complete_with_tools(
        &http(),
        &ToolRegistry::new(),
        &HookRegistry::new(),
        &guardrails,
        messages,
        &opts(server.uri()),
    )
    .await;

    let outcome = result.or_fail_with("should succeed after retry");
    assert_eq!(outcome.content.as_deref(), Some("clean response"));
}

// ---------------------------------------------------------------------------
// 5. output_guardrail_transforms_content
// ---------------------------------------------------------------------------

/// Output guardrail redacts matching text and returns the transformed content.
#[tokio::test]
async fn output_guardrail_transforms_content() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(text_response("call me at 555-123-4567")),
        )
        .mount(&server)
        .await;

    let guardrails = GuardrailRegistry::new();
    guardrails
        .add_output(GuardrailConfig {
            name: "redact-phone".into(),
            handler: Arc::new(
                BlocklistGuardrail::new(&[r"\b\d{3}-\d{3}-\d{4}\b"], BlocklistAction::Redact)
                    .or_fail()
                    .for_stages([GuardrailStage::Output]),
            ),
        })
        .await;

    let messages = vec![ChatMessage::text("user", "what is your phone?")];
    let outcome = complete_with_tools(
        &http(),
        &ToolRegistry::new(),
        &HookRegistry::new(),
        &guardrails,
        messages,
        &opts(server.uri()),
    )
    .await
    .or_fail();

    assert_eq!(outcome.content.as_deref(), Some("call me at [REDACTED]"));
}

// ---------------------------------------------------------------------------
// 6. max_length_guardrail_blocks_long_input
// ---------------------------------------------------------------------------

/// MaxLengthGuardrail blocks user messages that are too long.
#[tokio::test]
async fn max_length_guardrail_blocks_long_input() {
    let server = MockServer::start().await;
    // No mock needed — LLM should never be called.

    let guardrails = GuardrailRegistry::new();
    guardrails
        .add_input(GuardrailConfig {
            name: "max-len".into(),
            handler: Arc::new(MaxLengthGuardrail::new(
                Some(10),
                None,
                LengthStrategy::Block,
            )),
        })
        .await;

    let messages = vec![ChatMessage::text(
        "user",
        "this message is definitely more than 10 chars",
    )];
    let result = complete_with_tools(
        &http(),
        &ToolRegistry::new(),
        &HookRegistry::new(),
        &guardrails,
        messages,
        &opts(server.uri()),
    )
    .await;

    assert!(result.is_err());
    let err = result.err_or_fail();
    assert!(matches!(
        err.root_cause(),
        ChatError::Guardrail(GuardrailError {
            stage: GuardrailStage::Input,
            ..
        })
    ));
    assert_eq!(server.received_requests().await.or_fail().len(), 0);
}

// ---------------------------------------------------------------------------
// 10. custom_handler_blocks
// ---------------------------------------------------------------------------

/// A custom guardrail handler (using a closure via a helper struct) can block content.
struct LengthChecker(usize);

#[async_trait]
impl GuardrailHandler for LengthChecker {
    async fn check(&self, _stage: GuardrailStage, content: &str) -> GuardrailOutcome {
        if content.len() > self.0 {
            GuardrailOutcome::Block(format!("content too long: {} chars", content.len()))
        } else {
            GuardrailOutcome::Allow(content.to_string())
        }
    }
}

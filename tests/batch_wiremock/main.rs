//! Integration tests for `superglue::batch::batch_complete`.
//!
//! Covers: all-succeed, partial failure with CONTINUE / SKIP / FailFast,
//! concurrency limiting, id auto-assignment, usage aggregation, and
//! per-request system_prompt override.

use std::sync::Arc;
use std::sync::atomic::{AtomicI32, Ordering};

use serde_json::json;
use superglue::batch::{BatchConfig, BatchError, BatchRequest, ErrorStrategy, batch_complete};
use superglue::chat::ChatOptions;
use superglue::fixture::{Fixture as _, FixtureError as _};
use superglue::guardrails::GuardrailRegistry;
use superglue::hooks::HookRegistry;
use superglue::http::{ClientConfig, HttpClient};
use superglue::tools::ToolRegistry;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

mod batch_tests;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn http() -> HttpClient {
    // No retries, no rate limit — keep tests fast.
    let cfg = ClientConfig {
        retry: superglue::http::RetryPolicy {
            max_retries: 0,
            ..Default::default()
        },
        ..ClientConfig::default()
    };
    HttpClient::new(cfg).or_fail()
}

fn opts(base_url: String) -> ChatOptions {
    ChatOptions {
        base_url,
        api_key: secrecy::SecretString::from("sk-test".to_string()),
        model: "mock".into(),
        max_tool_rounds: 8,
        ..Default::default()
    }
}

fn text_response(content: &str) -> serde_json::Value {
    json!({
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "mock",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
    })
}

fn text_response_usage(content: &str, prompt: u32, completion: u32) -> serde_json::Value {
    json!({
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "mock",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion
        }
    })
}

fn error_response(status: u16) -> ResponseTemplate {
    ResponseTemplate::new(status).set_body_json(json!({
        "error": {"message": "upstream error", "type": "server_error"}
    }))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// All requests succeed — results are in input order.
#[tokio::test]
async fn batch_all_succeed() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(text_response("ok")))
        .expect(3)
        .mount(&server)
        .await;

    let http = Arc::new(http());
    let registry = Arc::new(ToolRegistry::new());
    let requests = vec![
        BatchRequest::new("q1").with_id("id-1"),
        BatchRequest::new("q2").with_id("id-2"),
        BatchRequest::new("q3").with_id("id-3"),
    ];

    let resp = batch_complete(
        http,
        registry,
        Arc::new(HookRegistry::new()),
        Arc::new(GuardrailRegistry::new()),
        requests,
        &opts(server.uri()),
        BatchConfig::default(),
    )
    .await
    .or_fail();

    assert_eq!(resp.total_requests, 3);
    assert_eq!(resp.successful, 3);
    assert_eq!(resp.failed, 0);
    assert_eq!(resp.results.len(), 3);

    // Order must match input.
    assert_eq!(resp.results[0].id, "id-1");
    assert_eq!(resp.results[1].id, "id-2");
    assert_eq!(resp.results[2].id, "id-3");

    for r in &resp.results {
        assert!(r.success);
        assert_eq!(r.content.as_deref(), Some("ok"));
        assert!(r.error.is_none());
    }
}

/// One request fails; CONTINUE keeps all results (success=false for the failed one).
#[tokio::test]
async fn batch_continue_on_partial_failure() {
    let server = MockServer::start().await;

    // First call → 500, subsequent calls → 200.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(error_response(500))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(text_response("ok")))
        .mount(&server)
        .await;

    let requests = vec![
        BatchRequest::new("fail").with_id("fail"),
        BatchRequest::new("ok-1").with_id("ok-1"),
        BatchRequest::new("ok-2").with_id("ok-2"),
    ];

    let config = BatchConfig {
        max_concurrent: 1, // serial so first request always fails first
        error_strategy: ErrorStrategy::Continue,
        ..Default::default()
    };
    let resp = batch_complete(
        Arc::new(http()),
        Arc::new(ToolRegistry::new()),
        Arc::new(HookRegistry::new()),
        Arc::new(GuardrailRegistry::new()),
        requests,
        &opts(server.uri()),
        config,
    )
    .await
    .or_fail();

    assert_eq!(resp.total_requests, 3);
    assert_eq!(resp.results.len(), 3);
    assert_eq!(resp.failed, 1);
    assert_eq!(resp.successful, 2);

    // The failed item should be "fail".
    let failed = resp.results.iter().find(|r| !r.success).or_fail();
    assert_eq!(failed.id, "fail");
    assert!(failed.error.is_some());
}

/// One request fails; SKIP removes it from results.
#[tokio::test]
async fn batch_skip_failures() {
    let server = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(error_response(500))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(text_response("ok")))
        .mount(&server)
        .await;

    let config = BatchConfig {
        max_concurrent: 1,
        error_strategy: ErrorStrategy::Skip,
        ..Default::default()
    };
    let requests = vec![
        BatchRequest::new("fail").with_id("fail"),
        BatchRequest::new("ok-1").with_id("ok-1"),
        BatchRequest::new("ok-2").with_id("ok-2"),
    ];

    let resp = batch_complete(
        Arc::new(http()),
        Arc::new(ToolRegistry::new()),
        Arc::new(HookRegistry::new()),
        Arc::new(GuardrailRegistry::new()),
        requests,
        &opts(server.uri()),
        config,
    )
    .await
    .or_fail();

    // total_requests is always the full count; results only contains successes.
    assert_eq!(resp.total_requests, 3);
    assert_eq!(resp.results.len(), 2);
    assert!(resp.results.iter().all(|r| r.success));
    assert!(resp.results.iter().all(|r| r.id != "fail"));
}

/// FailFast: returns BatchError when any request fails.
#[tokio::test]
async fn batch_fail_fast() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(error_response(500))
        .mount(&server)
        .await;

    let config = BatchConfig {
        max_concurrent: 1,
        error_strategy: ErrorStrategy::FailFast,
        ..Default::default()
    };
    let requests = vec![
        BatchRequest::new("will-fail").with_id("the-id"),
        BatchRequest::new("will-not-run"),
    ];

    let err = batch_complete(
        Arc::new(http()),
        Arc::new(ToolRegistry::new()),
        Arc::new(HookRegistry::new()),
        Arc::new(GuardrailRegistry::new()),
        requests,
        &opts(server.uri()),
        config,
    )
    .await
    .err_or_fail();

    match err {
        BatchError::FailFast { id, message } => {
            assert_eq!(id, "the-id");
            assert!(!message.is_empty());
        }
        other => panic!("expected FailFast, got {other}"),
    }
}

/// Empty batch returns an empty response without touching the server.
#[tokio::test]
async fn batch_empty_input() {
    let server = MockServer::start().await;
    // No mock registered — any request would panic.

    let resp = batch_complete(
        Arc::new(http()),
        Arc::new(ToolRegistry::new()),
        Arc::new(HookRegistry::new()),
        Arc::new(GuardrailRegistry::new()),
        vec![],
        &opts(server.uri()),
        BatchConfig::default(),
    )
    .await
    .or_fail();

    assert_eq!(resp.total_requests, 0);
    assert_eq!(resp.results.len(), 0);
    assert_eq!(resp.successful, 0);
    assert_eq!(resp.failed, 0);
    assert!(resp.total_usage.is_none());
}

/// Auto-assigned IDs are unique and non-empty.
#[tokio::test]
async fn batch_assigns_ids() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(text_response("ok")))
        .mount(&server)
        .await;

    let requests = vec![
        BatchRequest::new("q1"), // no id
        BatchRequest::new("q2"), // no id
        BatchRequest::new("q3").with_id("explicit"),
    ];

    let resp = batch_complete(
        Arc::new(http()),
        Arc::new(ToolRegistry::new()),
        Arc::new(HookRegistry::new()),
        Arc::new(GuardrailRegistry::new()),
        requests,
        &opts(server.uri()),
        BatchConfig::default(),
    )
    .await
    .or_fail();

    assert_eq!(resp.results.len(), 3);

    // Explicit id is preserved.
    assert_eq!(resp.results[2].id, "explicit");

    // Auto-assigned ids are non-empty.
    assert!(!resp.results[0].id.is_empty());
    assert!(!resp.results[1].id.is_empty());

    // All ids are distinct.
    let ids: std::collections::HashSet<&str> = resp.results.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(ids.len(), 3);
}

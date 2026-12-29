#![cfg(feature = "gateway")]

use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::json;
use tower::ServiceExt;
use wiremock::matchers::{body_json, method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

use superglue::fixture::Fixture as _;
use superglue::gateway::{
    RecordUsageParams, router, test_state, test_state_with_openai, test_state_with_provider,
};
use superglue::providers::ProviderId;

mod budget_tests;
mod cost_tests;
mod key_proxy_tests;
mod key_tests;
mod model_tests;
mod reject_tests;
mod route_tests;
mod unsupported_tests;
mod user_admin_tests;

const MASTER_KEY: &str = "test-master-key-12345";

#[test]
fn gateway_uses_llm_request_timeout() {
    let dir = tempfile::tempdir().or_fail();
    let state = test_state(MASTER_KEY, &dir.path().join("gw.db"));
    assert_eq!(state.http.config.timeout, Duration::from_secs(600));
    assert_eq!(
        state.http.config.stream_first_byte_timeout,
        Duration::from_secs(600)
    );
    assert_eq!(
        state.http.config.stream_idle_timeout,
        Duration::from_secs(180)
    );
}

#[tokio::test]
async fn admin_ui_serves_embedded_html() {
    let dir = tempfile::tempdir().or_fail();
    let state = test_state(MASTER_KEY, &dir.path().join("gw.db"));
    let response = router(state)
        .oneshot(
            Request::builder()
                .uri("/admin/")
                .body(Body::empty())
                .or_fail(),
        )
        .await
        .or_fail();
    assert_eq!(response.status(), StatusCode::OK);
    assert!(
        response.headers()["content-type"]
            .to_str()
            .or_fail()
            .starts_with("text/html")
    );
    let body = response.into_body().collect().await.or_fail().to_bytes();
    assert!(String::from_utf8_lossy(&body).contains("SuperGlue Gateway Admin"));
}

async fn body_to_json(body: Body) -> serde_json::Value {
    let bytes = body.collect().await.or_fail().to_bytes();
    serde_json::from_slice(&bytes).unwrap_or(json!({ "raw": String::from_utf8_lossy(&bytes) }))
}

fn auth_request(
    method: &str,
    uri: &str,
    key: &str,
    body: Option<serde_json::Value>,
) -> Request<Body> {
    let mut builder = Request::builder()
        .method(method)
        .uri(uri)
        .header("X-Superglue-Key", format!("Bearer {key}"));
    if let Some(b) = body {
        builder = builder.header("content-type", "application/json");
        builder
            .body(Body::from(serde_json::to_vec(&b).or_fail()))
            .or_fail()
    } else {
        builder.body(Body::empty()).or_fail()
    }
}

#[tokio::test]
async fn virtual_key_allowed_model_proxies_and_logs_usage() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "cmpl-test",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": "hi" },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15 }
        })))
        .mount(&server)
        .await;

    let dir = tempfile::tempdir().or_fail();
    let state = test_state_with_openai(
        MASTER_KEY,
        &dir.path().join("gw.db"),
        &server.uri(),
        "sk-test",
    );
    let app = router(state.clone());

    // Setup user + key via admin
    let setup = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/users",
            MASTER_KEY,
            Some(json!({ "user_id": "user-1", "alias": "Alice" })),
        ))
        .await
        .or_fail();
    assert_eq!(setup.status(), StatusCode::OK);

    let key_resp = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/keys",
            MASTER_KEY,
            Some(json!({
                "name": "test-key",
                "user_id": "user-1",
                "allowed_models": ["openai:gpt-4o-mini"]
            })),
        ))
        .await
        .or_fail();
    assert_eq!(key_resp.status(), StatusCode::OK);
    let key_json = body_to_json(key_resp.into_body()).await;
    let virtual_key = key_json["key"].as_str().or_fail();

    // Completion via virtual key
    let resp = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/chat/completions",
            virtual_key,
            Some(json!({
                "model": "openai:gpt-4o-mini",
                "messages": [{ "role": "user", "content": "hello" }]
            })),
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::OK);

    let usage = state.db.list_usage(None, None, 10).or_fail();
    assert_eq!(usage.len(), 1);
    assert_eq!(usage[0].user_id, "user-1");
    assert_eq!(usage[0].prompt_tokens, 10);
    assert!(usage[0].cost_usd > 0.0);
}

#[tokio::test]
async fn deactivated_virtual_key_is_rejected_after_cache() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "cmpl-test",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": "hi" },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15 }
        })))
        .mount(&server)
        .await;

    let dir = tempfile::tempdir().or_fail();
    let state = test_state_with_openai(
        MASTER_KEY,
        &dir.path().join("gw.db"),
        &server.uri(),
        "sk-test",
    );
    let app = router(state);

    app.clone()
        .oneshot(auth_request(
            "POST",
            "/v1/users",
            MASTER_KEY,
            Some(json!({ "user_id": "user-1", "alias": "Alice" })),
        ))
        .await
        .or_fail();

    let key_resp = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/keys",
            MASTER_KEY,
            Some(json!({
                "name": "test-key",
                "user_id": "user-1",
                "allowed_models": ["openai:gpt-4o-mini"]
            })),
        ))
        .await
        .or_fail();
    let key_json = body_to_json(key_resp.into_body()).await;
    let virtual_key = key_json["key"].as_str().or_fail();
    let key_id = key_json["id"].as_str().or_fail();

    let ok = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/chat/completions",
            virtual_key,
            Some(json!({
                "model": "openai:gpt-4o-mini",
                "messages": [{ "role": "user", "content": "hello" }]
            })),
        ))
        .await
        .or_fail();
    assert_eq!(ok.status(), StatusCode::OK);

    let patch = app
        .clone()
        .oneshot(auth_request(
            "PATCH",
            &format!("/v1/keys/{key_id}"),
            MASTER_KEY,
            Some(json!({ "active": false })),
        ))
        .await
        .or_fail();
    assert_eq!(patch.status(), StatusCode::OK);

    let denied = app
        .oneshot(auth_request(
            "POST",
            "/v1/chat/completions",
            virtual_key,
            Some(json!({
                "model": "openai:gpt-4o-mini",
                "messages": [{ "role": "user", "content": "hello" }]
            })),
        ))
        .await
        .or_fail();
    assert_eq!(denied.status(), StatusCode::UNAUTHORIZED);
}

async fn upstream_model_fetches(server: &MockServer) -> usize {
    server
        .received_requests()
        .await
        .or_fail()
        .into_iter()
        .filter(|request| request.url.path() == "/v1/models")
        .count()
}

fn multipart_request(
    uri: &str,
    key: &str,
    model: &str,
    filename: &str,
    file: &[u8],
) -> Request<Body> {
    let boundary = "----sgw-audio-test";
    let mut body = Vec::new();
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(file);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    Request::builder()
        .method("POST")
        .uri(uri)
        .header("X-Superglue-Key", format!("Bearer {key}"))
        .header(
            "content-type",
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(Body::from(body))
        .or_fail()
}

async fn setup_virtual_key(app: axum::Router, allowed_models: &[&str]) -> String {
    app.clone()
        .oneshot(auth_request(
            "POST",
            "/v1/users",
            MASTER_KEY,
            Some(json!({ "user_id": "user-1", "alias": "Alice" })),
        ))
        .await
        .or_fail();
    let key_resp = app
        .oneshot(auth_request(
            "POST",
            "/v1/keys",
            MASTER_KEY,
            Some(json!({
                "name": "test-key",
                "user_id": "user-1",
                "allowed_models": allowed_models
            })),
        ))
        .await
        .or_fail();
    body_to_json(key_resp.into_body()).await["key"]
        .as_str()
        .or_fail()
        .to_string()
}

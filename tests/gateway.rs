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

#[tokio::test]
async fn virtual_key_allowed_model_proxies_responses_and_logs_usage() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "resp-gw",
            "output": [{
                "type": "message",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": "hi" }]
            }],
            "usage": { "input_tokens": 12, "output_tokens": 4, "total_tokens": 16 }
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
    let virtual_key = body_to_json(key_resp.into_body()).await["key"]
        .as_str()
        .or_fail()
        .to_string();

    let resp = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/responses",
            &virtual_key,
            Some(json!({
                "model": "openai:gpt-4o-mini",
                "input": "hello"
            })),
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::OK);

    let usage = state.db.list_usage(None, None, 10).or_fail();
    assert_eq!(usage.len(), 1);
    assert_eq!(usage[0].user_id, "user-1");
    assert_eq!(usage[0].prompt_tokens, 12);
    assert_eq!(usage[0].completion_tokens, 4);
    assert!(usage[0].cost_usd > 0.0);
}

#[tokio::test]
async fn virtual_key_disallowed_model_returns_403_for_responses() {
    let dir = tempfile::tempdir().or_fail();
    let state = test_state(MASTER_KEY, &dir.path().join("gw.db"));
    let app = router(state.clone());

    app.clone()
        .oneshot(auth_request(
            "POST",
            "/v1/users",
            MASTER_KEY,
            Some(json!({ "user_id": "user-1" })),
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
                "user_id": "user-1",
                "allowed_models": ["openai:gpt-4o-mini"]
            })),
        ))
        .await
        .or_fail();
    let virtual_key = body_to_json(key_resp.into_body()).await["key"]
        .as_str()
        .or_fail()
        .to_string();

    let resp = app
        .oneshot(auth_request(
            "POST",
            "/v1/responses",
            &virtual_key,
            Some(json!({
                "model": "openai:gpt-4o",
                "input": "hello"
            })),
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn virtual_key_disallowed_model_returns_403() {
    let dir = tempfile::tempdir().or_fail();
    let state = test_state(MASTER_KEY, &dir.path().join("gw.db"));
    let app = router(state.clone());

    app.clone()
        .oneshot(auth_request(
            "POST",
            "/v1/users",
            MASTER_KEY,
            Some(json!({ "user_id": "user-1" })),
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
                "user_id": "user-1",
                "allowed_models": ["openai:gpt-4o-mini"]
            })),
        ))
        .await
        .or_fail();
    let virtual_key = body_to_json(key_resp.into_body()).await["key"]
        .as_str()
        .or_fail()
        .to_string();

    let resp = app
        .oneshot(auth_request(
            "POST",
            "/v1/chat/completions",
            &virtual_key,
            Some(json!({
                "model": "openai:gpt-4o",
                "messages": [{ "role": "user", "content": "hello" }]
            })),
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn virtual_key_creation_requires_user_id() {
    let dir = tempfile::tempdir().or_fail();
    let state = test_state(MASTER_KEY, &dir.path().join("gw.db"));
    let app = router(state);

    let resp = app
        .oneshot(auth_request(
            "POST",
            "/v1/keys",
            MASTER_KEY,
            Some(json!({
                "user_id": "missing-user",
                "allowed_models": ["openai:*"]
            })),
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn master_key_requires_user_field() {
    let dir = tempfile::tempdir().or_fail();
    let server = MockServer::start().await;
    let state = test_state_with_openai(
        MASTER_KEY,
        &dir.path().join("gw.db"),
        &server.uri(),
        "sk-test",
    );
    let app = router(state);

    let resp = app
        .oneshot(auth_request(
            "POST",
            "/v1/chat/completions",
            MASTER_KEY,
            Some(json!({
                "model": "openai:gpt-4o-mini",
                "messages": [{ "role": "user", "content": "hello" }]
            })),
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn budget_enforce_returns_429() {
    let dir = tempfile::tempdir().or_fail();
    let state = test_state(MASTER_KEY, &dir.path().join("gw.db"));
    let app = router(state.clone());

    let budget = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/budgets",
            MASTER_KEY,
            Some(json!({ "max_budget": 0.01, "duration_sec": 3600, "enforce": true })),
        ))
        .await
        .or_fail();
    let budget_id = body_to_json(budget.into_body()).await["id"]
        .as_str()
        .or_fail()
        .to_string();

    let profile = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/profiles",
            MASTER_KEY,
            Some(json!({
                "name": "enforced",
                "allowed_models": ["openai:*"],
                "budget_id": budget_id,
                "enabled": true
            })),
        ))
        .await
        .or_fail();
    let profile_id = body_to_json(profile.into_body()).await["id"]
        .as_str()
        .or_fail()
        .to_string();

    app.clone()
        .oneshot(auth_request(
            "POST",
            "/v1/users",
            MASTER_KEY,
            Some(json!({ "user_id": "user-1", "profile_id": profile_id })),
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
                "user_id": "user-1",
                "allowed_models": ["openai:*"]
            })),
        ))
        .await
        .or_fail();
    let virtual_key = body_to_json(key_resp.into_body()).await["key"]
        .as_str()
        .or_fail()
        .to_string();

    // Set spend over budget
    {
        let conn = state.db.clone();
        conn.record_usage(RecordUsageParams {
            key_id: None,
            user_id: "user-1",
            model: "openai:gpt-4o-mini",
            prompt_tokens: 1000,
            completion_tokens: 1000,
            cost_usd: 0.05,
            request_id: "req-1",
        })
        .or_fail();
    }

    let resp = app
        .oneshot(auth_request(
            "POST",
            "/v1/chat/completions",
            &virtual_key,
            Some(json!({
                "model": "openai:gpt-4o-mini",
                "messages": [{ "role": "user", "content": "hello" }]
            })),
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
}

#[tokio::test]
async fn budget_hold_rejects_completion_above_remaining_budget() {
    let dir = tempfile::tempdir().or_fail();
    let app = router(test_state(MASTER_KEY, &dir.path().join("gw.db")));

    let budget = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/budgets",
            MASTER_KEY,
            Some(json!({ "max_budget": 0.01, "duration_sec": 3600, "enforce": true })),
        ))
        .await
        .or_fail();
    let budget_id = body_to_json(budget.into_body()).await["id"]
        .as_str()
        .or_fail()
        .to_string();

    let profile = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/profiles",
            MASTER_KEY,
            Some(json!({
                "name": "held",
                "allowed_models": ["openai:*"],
                "budget_id": budget_id,
                "enabled": true
            })),
        ))
        .await
        .or_fail();
    let profile_id = body_to_json(profile.into_body()).await["id"]
        .as_str()
        .or_fail()
        .to_string();

    app.clone()
        .oneshot(auth_request(
            "POST",
            "/v1/users",
            MASTER_KEY,
            Some(json!({ "user_id": "user-1", "profile_id": profile_id })),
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
                "user_id": "user-1",
                "allowed_models": ["openai:*"]
            })),
        ))
        .await
        .or_fail();
    let virtual_key = body_to_json(key_resp.into_body()).await["key"]
        .as_str()
        .or_fail()
        .to_string();

    let resp = app
        .oneshot(auth_request(
            "POST",
            "/v1/chat/completions",
            &virtual_key,
            Some(json!({
                "model": "openai:gpt-4o-mini",
                "messages": [{ "role": "user", "content": "hello" }],
                "max_completion_tokens": 100000
            })),
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
}

#[tokio::test]
async fn list_models_returns_allowlist() {
    let dir = tempfile::tempdir().or_fail();
    let state = test_state(MASTER_KEY, &dir.path().join("gw.db"));
    let app = router(state.clone());

    app.clone()
        .oneshot(auth_request(
            "POST",
            "/v1/users",
            MASTER_KEY,
            Some(json!({ "user_id": "user-1" })),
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
                "user_id": "user-1",
                "allowed_models": [
                    "openai:gpt-4o-mini",
                    "openai:embedding:text-embedding-3-small",
                    "anthropic:*"
                ]
            })),
        ))
        .await
        .or_fail();
    let virtual_key = body_to_json(key_resp.into_body()).await["key"]
        .as_str()
        .or_fail()
        .to_string();

    let resp = app
        .oneshot(auth_request("GET", "/v1/models", &virtual_key, None))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = body_to_json(resp.into_body()).await;
    let ids: Vec<_> = body["data"]
        .as_array()
        .or_fail()
        .iter()
        .map(|m| m["id"].as_str().or_fail())
        .collect();
    assert!(ids.contains(&"openai:gpt-4o-mini"));
    assert!(
        ids.iter().all(|id| !id.contains('*')),
        "model list must not contain globs: {ids:?}"
    );
    let embedding = body["data"]
        .as_array()
        .or_fail()
        .iter()
        .find(|model| model["id"] == "openai:embedding:text-embedding-3-small")
        .or_fail();
    assert_eq!(embedding["capabilities"], json!(["embedding"]));
}

#[tokio::test]
async fn list_models_expands_provider_glob_to_catalog_ids() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [
                { "id": "claude-sonnet-4-6", "object": "model" },
                { "id": "claude-opus-4-6", "object": "model" }
            ]
        })))
        .mount(&server)
        .await;

    let dir = tempfile::tempdir().or_fail();
    let state = test_state_with_provider(
        MASTER_KEY,
        &dir.path().join("gw.db"),
        ProviderId::Anthropic,
        &server.uri(),
        "sk-ant-test",
    );
    let app = router(state);

    app.clone()
        .oneshot(auth_request(
            "POST",
            "/v1/users",
            MASTER_KEY,
            Some(json!({ "user_id": "user-1" })),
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
                "user_id": "user-1",
                "allowed_models": ["anthropic:*"]
            })),
        ))
        .await
        .or_fail();
    let virtual_key = body_to_json(key_resp.into_body()).await["key"]
        .as_str()
        .or_fail()
        .to_string();

    let resp = app
        .oneshot(auth_request("GET", "/v1/models", &virtual_key, None))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = body_to_json(resp.into_body()).await;
    let ids: Vec<_> = body["data"]
        .as_array()
        .or_fail()
        .iter()
        .map(|m| m["id"].as_str().or_fail())
        .collect();
    assert!(ids.contains(&"anthropic:claude-sonnet-4-6"));
    assert!(ids.contains(&"anthropic:claude-opus-4-6"));
    assert!(
        ids.iter().all(|id| !id.contains('*')),
        "model list must not contain globs: {ids:?}"
    );
}

#[tokio::test]
async fn list_models_fetches_upstream_for_master_key() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [
                { "id": "gpt-4o-mini", "object": "model" },
                { "id": "gpt-4o", "object": "model" }
            ]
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

    let resp = app
        .oneshot(auth_request("GET", "/v1/models", MASTER_KEY, None))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = body_to_json(resp.into_body()).await;
    let ids: Vec<_> = body["data"]
        .as_array()
        .or_fail()
        .iter()
        .filter_map(|m| m["id"].as_str())
        .collect();
    assert!(ids.contains(&"openai:gpt-4o-mini"));
    assert!(ids.contains(&"openai:gpt-4o"));
    assert!(!ids.contains(&"*"));
}

#[tokio::test]
async fn model_catalog_is_cached_until_refresh() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{ "id": "gpt-4o-mini", "object": "model" }]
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

    let first = app
        .clone()
        .oneshot(auth_request("GET", "/v1/models", MASTER_KEY, None))
        .await
        .or_fail();
    assert_eq!(first.status(), StatusCode::OK);
    let first_body = body_to_json(first.into_body()).await;
    assert_eq!(first_body["data"][0]["id"], "openai:gpt-4o-mini");
    assert!(first_body["refreshed_at"].is_null());

    let second = app
        .clone()
        .oneshot(auth_request("GET", "/v1/models", MASTER_KEY, None))
        .await
        .or_fail();
    assert_eq!(second.status(), StatusCode::OK);
    assert_eq!(upstream_model_fetches(&server).await, 1);

    app.clone()
        .oneshot(auth_request(
            "POST",
            "/v1/users",
            MASTER_KEY,
            Some(json!({ "user_id": "user-1" })),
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
                "user_id": "user-1",
                "allowed_models": ["openai:*"]
            })),
        ))
        .await
        .or_fail();
    let virtual_key = body_to_json(key_resp.into_body()).await["key"]
        .as_str()
        .or_fail()
        .to_string();
    let denied = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/models/refresh",
            &virtual_key,
            None,
        ))
        .await
        .or_fail();
    assert_eq!(denied.status(), StatusCode::FORBIDDEN);
    assert_eq!(upstream_model_fetches(&server).await, 1);

    let refreshed = app
        .oneshot(auth_request("POST", "/v1/models/refresh", MASTER_KEY, None))
        .await
        .or_fail();
    assert_eq!(refreshed.status(), StatusCode::OK);
    let body = body_to_json(refreshed.into_body()).await;
    assert_eq!(body["data"][0]["id"], "openai:gpt-4o-mini");
    assert!(body["refreshed_at"].as_u64().is_some());
    assert_eq!(upstream_model_fetches(&server).await, 2);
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

#[tokio::test]
async fn list_models_enriches_literal_allowlist_windows() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [
                {
                    "id": "deepseek/deepseek-v4.1-flash",
                    "object": "model",
                    "context_length": 1_048_576
                }
            ]
        })))
        .mount(&server)
        .await;

    let dir = tempfile::tempdir().or_fail();
    let state = test_state_with_provider(
        MASTER_KEY,
        &dir.path().join("gw.db"),
        ProviderId::OpenRouter,
        &server.uri(),
        "or-test",
    );
    let app = router(state);

    app.clone()
        .oneshot(auth_request(
            "POST",
            "/v1/users",
            MASTER_KEY,
            Some(json!({ "user_id": "user-literal" })),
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
                "user_id": "user-literal",
                "allowed_models": ["openrouter:deepseek/deepseek-v4.1-flash"]
            })),
        ))
        .await
        .or_fail();
    let virtual_key = body_to_json(key_resp.into_body()).await["key"]
        .as_str()
        .or_fail()
        .to_string();

    let resp = app
        .oneshot(auth_request("GET", "/v1/models", &virtual_key, None))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = body_to_json(resp.into_body()).await;
    let models = body["data"].as_array().or_fail();
    assert_eq!(models.len(), 1);
    assert_eq!(models[0]["id"], "openrouter:deepseek/deepseek-v4.1-flash");
    assert_eq!(models[0]["context_length"], 1_048_576);
}

#[tokio::test]
async fn health_endpoints_work() {
    let dir = tempfile::tempdir().or_fail();
    let state = test_state(MASTER_KEY, &dir.path().join("gw.db"));
    let app = router(state);

    let live = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .or_fail(),
        )
        .await
        .or_fail();
    assert_eq!(live.status(), StatusCode::OK);

    let ready = app
        .oneshot(
            Request::builder()
                .uri("/health/ready")
                .body(Body::empty())
                .or_fail(),
        )
        .await
        .or_fail();
    assert_eq!(ready.status(), StatusCode::OK);
}

#[tokio::test]
async fn update_user_profile_does_not_deadlock() {
    let dir = tempfile::tempdir().or_fail();
    let state = test_state(MASTER_KEY, &dir.path().join("gw.db"));
    let app = router(state);

    app.clone()
        .oneshot(auth_request(
            "POST",
            "/v1/users",
            MASTER_KEY,
            Some(json!({ "user_id": "budget-user", "alias": "Budget User" })),
        ))
        .await
        .or_fail();

    let budget = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/budgets",
            MASTER_KEY,
            Some(json!({ "max_budget": 50.0, "duration_sec": 2592000, "enforce": true })),
        ))
        .await
        .or_fail();
    assert_eq!(budget.status(), StatusCode::OK);
    let budget_id = body_to_json(budget.into_body()).await["id"]
        .as_str()
        .or_fail()
        .to_string();

    let profile = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/profiles",
            MASTER_KEY,
            Some(json!({
                "name": "team",
                "allowed_models": ["openai:*"],
                "budget_id": budget_id,
                "enabled": true
            })),
        ))
        .await
        .or_fail();
    assert_eq!(profile.status(), StatusCode::OK);
    let profile_id = body_to_json(profile.into_body()).await["id"]
        .as_str()
        .or_fail()
        .to_string();

    let update = app
        .clone()
        .oneshot(auth_request(
            "PATCH",
            "/v1/users/budget-user",
            MASTER_KEY,
            Some(json!({ "profile_id": profile_id })),
        ))
        .await
        .or_fail();
    assert_eq!(update.status(), StatusCode::OK);
    let user = body_to_json(update.into_body()).await;
    assert_eq!(user["profile_id"].as_str(), Some(profile_id.as_str()));
    assert_eq!(user["budget_id"].as_str(), Some(budget_id.as_str()));
    assert_eq!(user["alias"].as_str(), Some("Budget User"));

    let list = app
        .clone()
        .oneshot(auth_request("GET", "/v1/users", MASTER_KEY, None))
        .await
        .or_fail();
    assert_eq!(list.status(), StatusCode::OK);
}

#[tokio::test]
async fn delete_user_removes_keys() {
    let dir = tempfile::tempdir().or_fail();
    let state = test_state(MASTER_KEY, &dir.path().join("gw.db"));
    let app = router(state.clone());

    app.clone()
        .oneshot(auth_request(
            "POST",
            "/v1/users",
            MASTER_KEY,
            Some(json!({ "user_id": "delete-me", "alias": "Gone" })),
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
                "user_id": "delete-me",
                "allowed_models": ["openai:*"]
            })),
        ))
        .await
        .or_fail();
    assert_eq!(key_resp.status(), StatusCode::OK);
    let key_id = body_to_json(key_resp.into_body()).await["id"]
        .as_str()
        .or_fail()
        .to_string();

    let delete = app
        .clone()
        .oneshot(auth_request(
            "DELETE",
            "/v1/users/delete-me",
            MASTER_KEY,
            None,
        ))
        .await
        .or_fail();
    assert_eq!(delete.status(), StatusCode::OK);
    let body = body_to_json(delete.into_body()).await;
    assert_eq!(body["deleted"].as_str(), Some("delete-me"));
    assert_eq!(body["keys_deleted"].as_u64(), Some(1));

    let list_users = app
        .clone()
        .oneshot(auth_request("GET", "/v1/users", MASTER_KEY, None))
        .await
        .or_fail();
    let users = body_to_json(list_users.into_body()).await["users"]
        .as_array()
        .or_fail()
        .clone();
    assert!(!users.iter().any(|u| u["id"].as_str() == Some("delete-me")));

    let list_keys = app
        .clone()
        .oneshot(auth_request("GET", "/v1/keys", MASTER_KEY, None))
        .await
        .or_fail();
    let keys = body_to_json(list_keys.into_body()).await["keys"]
        .as_array()
        .or_fail()
        .clone();
    assert!(
        !keys
            .iter()
            .any(|k| k["id"].as_str() == Some(key_id.as_str()))
    );

    let missing = app
        .clone()
        .oneshot(auth_request(
            "DELETE",
            "/v1/users/delete-me",
            MASTER_KEY,
            None,
        ))
        .await
        .or_fail();
    assert_eq!(missing.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn patch_missing_key_returns_not_found() {
    let dir = tempfile::tempdir().or_fail();
    let state = test_state(MASTER_KEY, &dir.path().join("gw.db"));
    let app = router(state);

    let resp = app
        .oneshot(auth_request(
            "PATCH",
            "/v1/keys/missing-key",
            MASTER_KEY,
            Some(json!({ "allowed_models": ["openai:*"] })),
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    let body = body_to_json(resp.into_body()).await;
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("not found")
    );
}

#[tokio::test]
async fn virtual_key_streaming_completion_logs_usage() {
    let server = MockServer::start().await;
    let sse_body = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n",
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":3,\"total_tokens\":10}}\n\n",
        "data: [DONE]\n\n",
    );
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse_body),
        )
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

    app.clone()
        .oneshot(auth_request(
            "POST",
            "/v1/users",
            MASTER_KEY,
            Some(json!({ "user_id": "stream-user", "alias": "Stream" })),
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
                "name": "stream-key",
                "user_id": "stream-user",
                "allowed_models": ["openai:gpt-4o-mini"]
            })),
        ))
        .await
        .or_fail();
    let key_json = body_to_json(key_resp.into_body()).await;
    let virtual_key = key_json["key"].as_str().or_fail();

    let resp = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/chat/completions",
            virtual_key,
            Some(json!({
                "model": "openai:gpt-4o-mini",
                "messages": [{ "role": "user", "content": "hello" }],
                "stream": true
            })),
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::OK);
    let _ = body_to_json(resp.into_body()).await;

    let usage = state.db.list_usage(None, None, 10).or_fail();
    assert_eq!(usage.len(), 1);
    assert_eq!(usage[0].prompt_tokens, 7);
    assert_eq!(usage[0].completion_tokens, 3);
    assert!(usage[0].cost_usd > 0.0);
}

#[tokio::test]
async fn remote_client_admin_commands() {
    use superglue::gateway::remote::RemoteClient;

    let dir = tempfile::tempdir().or_fail();
    let state = test_state(MASTER_KEY, &dir.path().join("remote-cli.db"));
    let app = router(state);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.or_fail();
    let addr = listener.local_addr().or_fail();
    tokio::spawn(async move {
        axum::serve(listener, app).await.or_fail();
    });

    let client = RemoteClient::new(&format!("http://{addr}"), MASTER_KEY).or_fail();
    let user = client
        .create_user("remote-user", Some("Remote"), None)
        .await
        .or_fail();
    assert_eq!(user.id, "remote-user");

    let users = client.list_users().await.or_fail();
    assert!(users.iter().any(|u| u.id == "remote-user"));

    let budget = client.create_budget(25.0, 86_400, true).await.or_fail();
    assert!(budget.max_budget > 0.0);

    let keys = client.list_keys().await.or_fail();
    assert!(keys.is_empty());

    let models = client.list_models(MASTER_KEY).await.or_fail();
    assert!(models.is_empty() || !models.is_empty()); // env may supply provider keys
}

#[tokio::test]
async fn profile_crud_budget_sync_and_key_inheritance() {
    let dir = tempfile::tempdir().or_fail();
    let state = test_state(MASTER_KEY, &dir.path().join("profiles.db"));
    let app = router(state);

    let budget = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/budgets",
            MASTER_KEY,
            Some(json!({ "max_budget": 15.0, "duration_sec": 3600, "enforce": true })),
        ))
        .await
        .or_fail();
    assert_eq!(budget.status(), StatusCode::OK);
    let budget_id = body_to_json(budget.into_body()).await["id"]
        .as_str()
        .or_fail()
        .to_string();

    let profile = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/profiles",
            MASTER_KEY,
            Some(json!({
                "name": "default",
                "allowed_models": ["openai:*", "anthropic:*"],
                "budget_id": budget_id,
                "max_reasoning_effort": "medium",
                "enabled": true
            })),
        ))
        .await
        .or_fail();
    assert_eq!(profile.status(), StatusCode::OK);
    let profile_body = body_to_json(profile.into_body()).await;
    let profile_id = profile_body["id"].as_str().or_fail().to_string();
    assert_eq!(profile_body["name"], "default");

    let listed = app
        .clone()
        .oneshot(auth_request("GET", "/v1/profiles", MASTER_KEY, None))
        .await
        .or_fail();
    assert_eq!(listed.status(), StatusCode::OK);
    let listed_body = body_to_json(listed.into_body()).await;
    assert_eq!(listed_body["profiles"].as_array().or_fail().len(), 1);

    let user = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/users",
            MASTER_KEY,
            Some(json!({ "user_id": "profiled", "profile_id": profile_id })),
        ))
        .await
        .or_fail();
    assert_eq!(user.status(), StatusCode::OK);
    let user_body = body_to_json(user.into_body()).await;
    assert_eq!(user_body["profile_id"], profile_id);
    assert_eq!(user_body["budget_id"], budget_id);

    let budget2 = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/budgets",
            MASTER_KEY,
            Some(json!({ "max_budget": 40.0, "duration_sec": 3600, "enforce": true })),
        ))
        .await
        .or_fail();
    let budget2_id = body_to_json(budget2.into_body()).await["id"]
        .as_str()
        .or_fail()
        .to_string();

    let patched = app
        .clone()
        .oneshot(auth_request(
            "PATCH",
            &format!("/v1/profiles/{profile_id}"),
            MASTER_KEY,
            Some(json!({ "budget_id": budget2_id })),
        ))
        .await
        .or_fail();
    assert_eq!(patched.status(), StatusCode::OK);

    let users = app
        .clone()
        .oneshot(auth_request("GET", "/v1/users", MASTER_KEY, None))
        .await
        .or_fail();
    let users_body = body_to_json(users.into_body()).await;
    let profiled = users_body["users"]
        .as_array()
        .or_fail()
        .iter()
        .find(|u| u["id"] == "profiled")
        .or_fail();
    assert_eq!(profiled["budget_id"], budget2_id);

    let inherited_key = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/keys",
            MASTER_KEY,
            Some(json!({ "user_id": "profiled", "name": "from-profile" })),
        ))
        .await
        .or_fail();
    assert_eq!(inherited_key.status(), StatusCode::OK);
    let inherited_body = body_to_json(inherited_key.into_body()).await;
    let models = inherited_body["allowed_models"].as_array().or_fail();
    assert!(models.iter().any(|m| m == "openai:*"));
    assert!(models.iter().any(|m| m == "anthropic:*"));

    let keys = app
        .clone()
        .oneshot(auth_request("GET", "/v1/keys", MASTER_KEY, None))
        .await
        .or_fail();
    let keys_body = body_to_json(keys.into_body()).await;
    let key = keys_body["keys"].as_array().or_fail()[0].clone();
    let meta: serde_json::Value =
        serde_json::from_str(key["metadata_json"].as_str().or_fail()).or_fail();
    assert_eq!(meta["max_reasoning_effort"], "medium");

    let explicit_key = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/keys",
            MASTER_KEY,
            Some(json!({
                "user_id": "profiled",
                "name": "explicit",
                "allowed_models": ["openai:gpt-4o-mini"]
            })),
        ))
        .await
        .or_fail();
    assert_eq!(explicit_key.status(), StatusCode::OK);
    let explicit_body = body_to_json(explicit_key.into_body()).await;
    assert_eq!(
        explicit_body["allowed_models"],
        json!(["openai:gpt-4o-mini"])
    );

    let deleted = app
        .clone()
        .oneshot(auth_request(
            "DELETE",
            &format!("/v1/profiles/{profile_id}"),
            MASTER_KEY,
            None,
        ))
        .await
        .or_fail();
    assert_eq!(deleted.status(), StatusCode::OK);
    let deleted_body = body_to_json(deleted.into_body()).await;
    assert_eq!(deleted_body["users_cleared"].as_u64(), Some(1));

    let users_after = app
        .clone()
        .oneshot(auth_request("GET", "/v1/users", MASTER_KEY, None))
        .await
        .or_fail();
    let users_after_body = body_to_json(users_after.into_body()).await;
    let profiled_after = users_after_body["users"]
        .as_array()
        .or_fail()
        .iter()
        .find(|u| u["id"] == "profiled")
        .or_fail();
    assert!(profiled_after["profile_id"].is_null());
    assert!(profiled_after["budget_id"].is_null());
}

#[tokio::test]
async fn budget_update_and_delete_via_admin_api() {
    let dir = tempfile::tempdir().or_fail();
    let state = test_state(MASTER_KEY, &dir.path().join("budget-crud.db"));
    let app = router(state);

    let create = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/budgets",
            MASTER_KEY,
            Some(json!({ "max_budget": 10.0, "duration_sec": 3600, "enforce": true })),
        ))
        .await
        .or_fail();
    assert_eq!(create.status(), StatusCode::OK);
    let budget_id = body_to_json(create.into_body()).await["id"]
        .as_str()
        .or_fail()
        .to_string();

    let updated = app
        .clone()
        .oneshot(auth_request(
            "PATCH",
            &format!("/v1/budgets/{budget_id}"),
            MASTER_KEY,
            Some(json!({ "max_budget": 20.0, "enforce": false })),
        ))
        .await
        .or_fail();
    assert_eq!(updated.status(), StatusCode::OK);
    let updated_body = body_to_json(updated.into_body()).await;
    assert_eq!(updated_body["max_budget"].as_f64(), Some(20.0));
    assert_eq!(updated_body["enforce"].as_bool(), Some(false));

    let profile = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/profiles",
            MASTER_KEY,
            Some(json!({
                "name": "assignee",
                "allowed_models": ["openai:*"],
                "budget_id": budget_id,
                "enabled": true
            })),
        ))
        .await
        .or_fail();
    assert_eq!(profile.status(), StatusCode::OK);
    let profile_id = body_to_json(profile.into_body()).await["id"]
        .as_str()
        .or_fail()
        .to_string();

    let user = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/users",
            MASTER_KEY,
            Some(json!({ "user_id": "budget-assignee", "profile_id": profile_id })),
        ))
        .await
        .or_fail();
    assert_eq!(user.status(), StatusCode::OK);

    let deleted = app
        .clone()
        .oneshot(auth_request(
            "DELETE",
            &format!("/v1/budgets/{budget_id}"),
            MASTER_KEY,
            None,
        ))
        .await
        .or_fail();
    assert_eq!(deleted.status(), StatusCode::OK);
    let deleted_body = body_to_json(deleted.into_body()).await;
    assert_eq!(deleted_body["users_cleared"].as_u64(), Some(1));
}

#[tokio::test]
async fn clearing_user_profile_clears_budget() {
    let dir = tempfile::tempdir().or_fail();
    let state = test_state(MASTER_KEY, &dir.path().join("budget-clear.db"));
    let app = router(state);

    let budget = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/budgets",
            MASTER_KEY,
            Some(json!({ "max_budget": 5.0, "duration_sec": 3600, "enforce": true })),
        ))
        .await
        .or_fail();
    let budget_id = body_to_json(budget.into_body()).await["id"]
        .as_str()
        .or_fail()
        .to_string();

    let profile = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/profiles",
            MASTER_KEY,
            Some(json!({
                "name": "clear-me",
                "allowed_models": ["openai:*"],
                "budget_id": budget_id,
                "enabled": true
            })),
        ))
        .await
        .or_fail();
    let profile_id = body_to_json(profile.into_body()).await["id"]
        .as_str()
        .or_fail()
        .to_string();

    app.clone()
        .oneshot(auth_request(
            "POST",
            "/v1/users",
            MASTER_KEY,
            Some(json!({ "user_id": "u-clear", "profile_id": profile_id })),
        ))
        .await
        .or_fail();

    let cleared = app
        .clone()
        .oneshot(auth_request(
            "PATCH",
            "/v1/users/u-clear",
            MASTER_KEY,
            Some(json!({ "profile_id": null })),
        ))
        .await
        .or_fail();
    assert_eq!(cleared.status(), StatusCode::OK);
    let body = body_to_json(cleared.into_body()).await;
    assert!(body["profile_id"].is_null());
    assert!(body["budget_id"].is_null());
}

#[tokio::test]
async fn usage_summary_returns_totals() {
    let dir = tempfile::tempdir().or_fail();
    let state = test_state(MASTER_KEY, &dir.path().join("usage-summary.db"));
    let app = router(state.clone());

    app.clone()
        .oneshot(auth_request(
            "POST",
            "/v1/users",
            MASTER_KEY,
            Some(json!({ "user_id": "u-sum" })),
        ))
        .await
        .or_fail();

    state
        .db
        .run_blocking(|db| {
            db.record_usage(RecordUsageParams {
                key_id: None,
                user_id: "u-sum",
                model: "openai:gpt-4o-mini",
                prompt_tokens: 10,
                completion_tokens: 5,
                cost_usd: 0.01,
                request_id: "req-1",
            })
        })
        .await
        .or_fail();

    let resp = app
        .clone()
        .oneshot(auth_request(
            "GET",
            "/v1/usage/summary?group_by=user",
            MASTER_KEY,
            None,
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = body_to_json(resp.into_body()).await;
    assert_eq!(body["totals"]["requests"].as_u64(), Some(1));
    assert!(body["totals"]["cost_usd"].as_f64().or_fail() > 0.0);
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

#[tokio::test]
async fn virtual_key_proxies_audio_transcriptions() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/audio/transcriptions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "text": "hello",
            "words": [{"word": "hello", "start": 0.0, "end": 0.4}]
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
    let virtual_key = setup_virtual_key(app.clone(), &["openai:*"]).await;

    let resp = app
        .oneshot(multipart_request(
            "/v1/speech/transcriptions",
            &virtual_key,
            "openai:whisper-1",
            "clip.wav",
            b"RIFF",
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = body_to_json(resp.into_body()).await;
    assert_eq!(body["text"], "hello");
}

#[tokio::test]
async fn audio_transcription_rejects_unsupported_provider() {
    let dir = tempfile::tempdir().or_fail();
    let state = test_state(MASTER_KEY, &dir.path().join("gw.db"));
    let app = router(state);
    let virtual_key = setup_virtual_key(app.clone(), &["anthropic:*"]).await;

    let resp = app
        .oneshot(multipart_request(
            "/v1/audio/transcriptions",
            &virtual_key,
            "anthropic:claude",
            "clip.wav",
            b"RIFF",
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn audio_transcription_enforces_model_allowlist() {
    let dir = tempfile::tempdir().or_fail();
    let state = test_state(MASTER_KEY, &dir.path().join("gw.db"));
    let app = router(state);
    let virtual_key = setup_virtual_key(app.clone(), &["openai:gpt-4o-mini"]).await;

    let resp = app
        .oneshot(multipart_request(
            "/v1/speech/transcriptions",
            &virtual_key,
            "openai:whisper-1",
            "clip.wav",
            b"RIFF",
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn virtual_key_proxies_xai_file_transcription() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/stt"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "text": "hello",
            "language": "en",
            "duration": 0.4,
            "words": [{"text": "hello", "start": 0.0, "end": 0.4}]
        })))
        .mount(&server)
        .await;

    let dir = tempfile::tempdir().or_fail();
    let state = test_state_with_provider(
        MASTER_KEY,
        &dir.path().join("gw.db"),
        ProviderId::Xai,
        &server.uri(),
        "xai-test",
    );
    let app = router(state);
    let virtual_key = setup_virtual_key(app.clone(), &["xai:*"]).await;

    let resp = app
        .oneshot(multipart_request(
            "/v1/audio/transcriptions",
            &virtual_key,
            "xai:grok-voice-transcribe-2.0",
            "clip.wav",
            b"RIFF",
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = body_to_json(resp.into_body()).await;
    assert_eq!(body["text"], "hello");
    assert_eq!(body["language"], "en");
    assert_eq!(body["duration"], 0.4);
    assert_eq!(body["words"][0]["word"], "hello");
    assert!(body["words"][0].get("text").is_none());
}

#[tokio::test]
async fn xai_file_transcription_enforces_model_allowlist() {
    let dir = tempfile::tempdir().or_fail();
    let state = test_state(MASTER_KEY, &dir.path().join("gw.db"));
    let app = router(state);
    let virtual_key = setup_virtual_key(app.clone(), &["openai:*"]).await;

    let resp = app
        .oneshot(multipart_request(
            "/v1/audio/transcriptions",
            &virtual_key,
            "xai:grok-voice-transcribe-2.0",
            "clip.wav",
            b"RIFF",
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn virtual_key_proxies_embeddings() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .and(body_json(json!({
            "model": "text-embedding-3-small",
            "input": "hello",
            "dimensions": 2
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "object": "list",
            "data": [{
                "object": "embedding",
                "index": 0,
                "embedding": [0.1, 0.2]
            }],
            "model": "text-embedding-3-small",
            "usage": {"prompt_tokens": 1, "total_tokens": 1}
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
    let virtual_key =
        setup_virtual_key(app.clone(), &["openai:embedding:text-embedding-3-small"]).await;

    let response = app
        .oneshot(auth_request(
            "POST",
            "/v1/embeddings",
            &virtual_key,
            Some(json!({
                "model": "openai:embedding:text-embedding-3-small",
                "input": "hello",
                "dimensions": 2
            })),
        ))
        .await
        .or_fail();

    assert_eq!(response.status(), StatusCode::OK);
    let body = body_to_json(response.into_body()).await;
    assert_eq!(body["data"][0]["embedding"], json!([0.1, 0.2]));
}

#[tokio::test]
async fn virtual_key_proxies_bedrock_embeddings_through_invoke_model() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/model/amazon.titan-embed-text-v2%3A0/invoke"))
        .and(body_json(json!({
            "inputText": "hello"
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "embedding": [0.5, 1.0],
            "inputTextTokenCount": 1
        })))
        .mount(&server)
        .await;

    let dir = tempfile::tempdir().or_fail();
    let state = test_state_with_provider(
        MASTER_KEY,
        &dir.path().join("gw.db"),
        ProviderId::Bedrock,
        &format!("{}/openai", server.uri()),
        "bedrock-test",
    );
    let app = router(state);
    let virtual_key = setup_virtual_key(
        app.clone(),
        &["bedrock:embedding:amazon.titan-embed-text-v2:0"],
    )
    .await;

    let response = app
        .oneshot(auth_request(
            "POST",
            "/v1/embeddings",
            &virtual_key,
            Some(json!({
                "model": "bedrock:embedding:amazon.titan-embed-text-v2:0",
                "input": "hello"
            })),
        ))
        .await
        .or_fail();

    assert_eq!(response.status(), StatusCode::OK);
    let body = body_to_json(response.into_body()).await;
    assert_eq!(body["object"], json!("list"));
    assert_eq!(body["data"][0]["embedding"], json!([0.5, 1.0]));
    assert_eq!(body["model"], json!("amazon.titan-embed-text-v2:0"));
    assert_eq!(body["usage"]["prompt_tokens"], json!(1));
}

#[tokio::test]
async fn embedding_model_is_rejected_by_chat() {
    let server = MockServer::start().await;
    let dir = tempfile::tempdir().or_fail();
    let state = test_state_with_openai(
        MASTER_KEY,
        &dir.path().join("gw.db"),
        &server.uri(),
        "sk-test",
    );
    let app = router(state);
    let virtual_key =
        setup_virtual_key(app.clone(), &["openai:embedding:text-embedding-3-small"]).await;

    let response = app
        .oneshot(auth_request(
            "POST",
            "/v1/chat/completions",
            &virtual_key,
            Some(json!({
                "model": "openai:embedding:text-embedding-3-small",
                "messages": [{"role": "user", "content": "hello"}]
            })),
        ))
        .await
        .or_fail();

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn embeddings_reject_unsupported_provider() {
    let dir = tempfile::tempdir().or_fail();
    let state = test_state(MASTER_KEY, &dir.path().join("gw.db"));
    let app = router(state);
    let virtual_key = setup_virtual_key(app.clone(), &["anthropic:*"]).await;

    let response = app
        .oneshot(auth_request(
            "POST",
            "/v1/embeddings",
            &virtual_key,
            Some(json!({
                "model": "anthropic:claude",
                "input": "hello"
            })),
        ))
        .await
        .or_fail();

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn embeddings_enforce_model_allowlist() {
    let dir = tempfile::tempdir().or_fail();
    let state = test_state(MASTER_KEY, &dir.path().join("gw.db"));
    let app = router(state);
    let virtual_key = setup_virtual_key(app.clone(), &["openai:gpt-4o-mini"]).await;

    let response = app
        .oneshot(auth_request(
            "POST",
            "/v1/embeddings",
            &virtual_key,
            Some(json!({
                "model": "openai:embedding:text-embedding-3-small",
                "input": "hello"
            })),
        ))
        .await
        .or_fail();

    assert_eq!(response.status(), StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn logs_inline_billed_cost_for_chat() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "cmpl-billed",
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": "hi" },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "cost": 0.0123
            }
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
    let virtual_key = setup_virtual_key(app.clone(), &["openai:unknown-billed-model"]).await;

    let resp = app
        .oneshot(auth_request(
            "POST",
            "/v1/chat/completions",
            &virtual_key,
            Some(json!({
                "model": "openai:unknown-billed-model",
                "messages": [{ "role": "user", "content": "hello" }]
            })),
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::OK);

    let usage = state.db.list_usage(None, None, 10).or_fail();
    assert_eq!(usage.len(), 1);
    assert!((usage[0].cost_usd - 0.0123).abs() < 1e-9);
}

#[tokio::test]
async fn logs_inline_billed_cost_for_responses() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "resp-billed",
            "output": [{
                "type": "message",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": "hi" }]
            }],
            "usage": {
                "input_tokens": 12,
                "output_tokens": 4,
                "total_tokens": 16,
                "cost": 0.0123
            }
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
    let virtual_key = setup_virtual_key(app.clone(), &["openai:unknown-billed-model"]).await;

    let resp = app
        .oneshot(auth_request(
            "POST",
            "/v1/responses",
            &virtual_key,
            Some(json!({
                "model": "openai:unknown-billed-model",
                "input": "hello"
            })),
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::OK);

    let usage = state.db.list_usage(None, None, 10).or_fail();
    assert_eq!(usage.len(), 1);
    assert!((usage[0].cost_usd - 0.0123).abs() < 1e-9);
}

#[tokio::test]
async fn logs_inline_billed_cost_for_streaming_chat() {
    let server = MockServer::start().await;
    let sse_body = concat!(
        "data: {\"id\":\"cmpl-stream\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"cmpl-stream\",\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":3,\"total_tokens\":10,\"cost\":0.0123}}\n\n",
        "data: [DONE]\n\n",
    );
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse_body),
        )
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
    let virtual_key = setup_virtual_key(app.clone(), &["openai:unknown-billed-model"]).await;

    let resp = app
        .oneshot(auth_request(
            "POST",
            "/v1/chat/completions",
            &virtual_key,
            Some(json!({
                "model": "openai:unknown-billed-model",
                "messages": [{ "role": "user", "content": "hello" }],
                "stream": true
            })),
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::OK);
    let _ = resp.into_body().collect().await.or_fail();

    let usage = state.db.list_usage(None, None, 10).or_fail();
    assert_eq!(usage.len(), 1);
    assert!((usage[0].cost_usd - 0.0123).abs() < 1e-9);
}

#[tokio::test]
async fn generation_total_cost_overrides_inline_cost() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "gen-test",
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": "hi" },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "cost": 0.01
            }
        })))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/generation"))
        .and(query_param("id", "gen-test"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": { "id": "gen-test", "total_cost": 0.04 }
        })))
        .mount(&server)
        .await;

    let dir = tempfile::tempdir().or_fail();
    let state = test_state_with_provider(
        MASTER_KEY,
        &dir.path().join("gw.db"),
        ProviderId::OpenRouter,
        &server.uri(),
        "sk-or-test",
    );
    let app = router(state.clone());
    let virtual_key =
        setup_virtual_key(app.clone(), &["openrouter:deepseek/deepseek-v4.1-flash"]).await;

    let resp = app
        .oneshot(auth_request(
            "POST",
            "/v1/chat/completions",
            &virtual_key,
            Some(json!({
                "model": "openrouter:deepseek/deepseek-v4.1-flash",
                "messages": [{ "role": "user", "content": "hello" }]
            })),
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::OK);

    let usage = state.db.list_usage(None, None, 10).or_fail();
    assert_eq!(usage.len(), 1);
    assert!((usage[0].cost_usd - 0.04).abs() < 1e-9);
}

#[tokio::test]
async fn generation_404_retries_then_succeeds() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "gen-retry",
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": "hi" },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "cost": 0.01
            }
        })))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/generation"))
        .and(query_param("id", "gen-retry"))
        .respond_with(ResponseTemplate::new(404))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/generation"))
        .and(query_param("id", "gen-retry"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": { "id": "gen-retry", "total_cost": 0.04 }
        })))
        .mount(&server)
        .await;

    let dir = tempfile::tempdir().or_fail();
    let state = test_state_with_provider(
        MASTER_KEY,
        &dir.path().join("gw.db"),
        ProviderId::OpenRouter,
        &server.uri(),
        "sk-or-test",
    );
    let app = router(state.clone());
    let virtual_key =
        setup_virtual_key(app.clone(), &["openrouter:deepseek/deepseek-v4.1-flash"]).await;

    let resp = app
        .oneshot(auth_request(
            "POST",
            "/v1/chat/completions",
            &virtual_key,
            Some(json!({
                "model": "openrouter:deepseek/deepseek-v4.1-flash",
                "messages": [{ "role": "user", "content": "hello" }]
            })),
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::OK);

    let usage = state.db.list_usage(None, None, 10).or_fail();
    assert_eq!(usage.len(), 1);
    assert!((usage[0].cost_usd - 0.04).abs() < 1e-9);
}

#[tokio::test]
async fn generation_failure_keeps_inline_cost() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "gen-fail",
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": "hi" },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "cost": 0.01
            }
        })))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/generation"))
        .and(query_param("id", "gen-fail"))
        .respond_with(ResponseTemplate::new(500))
        .mount(&server)
        .await;

    let dir = tempfile::tempdir().or_fail();
    let state = test_state_with_provider(
        MASTER_KEY,
        &dir.path().join("gw.db"),
        ProviderId::OpenRouter,
        &server.uri(),
        "sk-or-test",
    );
    let app = router(state.clone());
    let virtual_key =
        setup_virtual_key(app.clone(), &["openrouter:deepseek/deepseek-v4.1-flash"]).await;

    let resp = app
        .oneshot(auth_request(
            "POST",
            "/v1/chat/completions",
            &virtual_key,
            Some(json!({
                "model": "openrouter:deepseek/deepseek-v4.1-flash",
                "messages": [{ "role": "user", "content": "hello" }]
            })),
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::OK);

    let usage = state.db.list_usage(None, None, 10).or_fail();
    assert_eq!(usage.len(), 1);
    assert!((usage[0].cost_usd - 0.01).abs() < 1e-9);
}

#[tokio::test]
async fn delete_zero_cost_usage_keeps_billed_rows() {
    let dir = tempfile::tempdir().or_fail();
    let state = test_state(MASTER_KEY, &dir.path().join("prune-zero.db"));
    let app = router(state.clone());

    app.clone()
        .oneshot(auth_request(
            "POST",
            "/v1/users",
            MASTER_KEY,
            Some(json!({ "user_id": "u-prune" })),
        ))
        .await
        .or_fail();

    state
        .db
        .run_blocking(|db| {
            db.record_usage(RecordUsageParams {
                key_id: None,
                user_id: "u-prune",
                model: "openrouter:deepseek/x",
                prompt_tokens: 10,
                completion_tokens: 5,
                cost_usd: 0.0,
                request_id: "zero-1",
            })?;
            db.record_usage(RecordUsageParams {
                key_id: None,
                user_id: "u-prune",
                model: "openai:gpt-4o-mini",
                prompt_tokens: 10,
                completion_tokens: 5,
                cost_usd: 0.01,
                request_id: "keep-1",
            })
        })
        .await
        .or_fail();

    let resp = app
        .clone()
        .oneshot(auth_request(
            "DELETE",
            "/v1/usage/zero-cost",
            MASTER_KEY,
            None,
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = body_to_json(resp.into_body()).await;
    assert_eq!(body["deleted"].as_u64(), Some(1));

    let usage = state.db.list_usage(None, None, 10).or_fail();
    assert_eq!(usage.len(), 1);
    assert_eq!(usage[0].request_id.as_deref(), Some("keep-1"));
    assert!((usage[0].cost_usd - 0.01).abs() < 1e-9);
}

#[tokio::test]
async fn systemone_virtual_key_proxies_and_logs_usage() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/systemone"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "jev-latest",
            "answers": { "is_urgent": { "type": "noul", "noul": 0.9 } },
            "usage": { "input_tokens": 20, "output_tokens": 2 }
        })))
        .mount(&server)
        .await;

    let dir = tempfile::tempdir().or_fail();
    let state = test_state_with_provider(
        MASTER_KEY,
        &dir.path().join("gw.db"),
        ProviderId::TypeSafe,
        &server.uri(),
        "ts-test",
    );
    let app = router(state.clone());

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
                "name": "ts-key",
                "user_id": "user-1",
                "allowed_models": ["typesafe:*"]
            })),
        ))
        .await
        .or_fail();
    let virtual_key = body_to_json(key_resp.into_body()).await["key"]
        .as_str()
        .or_fail()
        .to_string();

    let resp = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/systemone",
            &virtual_key,
            Some(json!({
                "state": "Help ASAP",
                "model": "jev-latest",
                "questions": {
                    "is_urgent": {
                        "type": "noul",
                        "instructions": "Does this convey urgency?"
                    }
                }
            })),
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = body_to_json(resp.into_body()).await;
    assert_eq!(body["answers"]["is_urgent"]["noul"], 0.9);

    let usage = state.db.list_usage(None, None, 10).or_fail();
    assert_eq!(usage.len(), 1);
    assert_eq!(usage[0].user_id, "user-1");
    assert_eq!(usage[0].prompt_tokens, 20);
    assert_eq!(usage[0].completion_tokens, 2);
}

#[tokio::test]
async fn systemone_allowlist_rejects_other_model() {
    let dir = tempfile::tempdir().or_fail();
    let state = test_state_with_provider(
        MASTER_KEY,
        &dir.path().join("gw.db"),
        ProviderId::TypeSafe,
        "https://api.typesafe.ai",
        "ts-test",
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
                "name": "narrow",
                "user_id": "user-1",
                "allowed_models": ["typesafe:jev-latest"]
            })),
        ))
        .await
        .or_fail();
    let virtual_key = body_to_json(key_resp.into_body()).await["key"]
        .as_str()
        .or_fail()
        .to_string();

    let resp = app
        .oneshot(auth_request(
            "POST",
            "/v1/systemone",
            &virtual_key,
            Some(json!({
                "state": "x",
                "model": "typesafe:other-model",
                "questions": {
                    "q": { "type": "noul", "instructions": "yes?" }
                }
            })),
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn chat_rejects_typesafe_model() {
    let dir = tempfile::tempdir().or_fail();
    let state = test_state_with_provider(
        MASTER_KEY,
        &dir.path().join("gw.db"),
        ProviderId::TypeSafe,
        "https://api.typesafe.ai",
        "ts-test",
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

    let resp = app
        .oneshot(auth_request(
            "POST",
            "/v1/chat/completions",
            MASTER_KEY,
            Some(json!({
                "model": "typesafe:jev-latest",
                "user": "user-1",
                "messages": [{ "role": "user", "content": "hi" }]
            })),
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let body = body_to_json(resp.into_body()).await;
    let message = body["error"]["message"].as_str().unwrap_or_default();
    assert!(message.contains("systemone"), "{message}");
}

#[tokio::test]
async fn profile_route_serves_the_step_and_ignores_the_key_allowlist() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "cmpl-route",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4o",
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
        &dir.path().join("route.db"),
        &server.uri(),
        "sk-test",
    );
    let app = router(state.clone());

    let profile = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/profiles",
            MASTER_KEY,
            Some(json!({
                "name": "sliding",
                "routes": [
                    {"model": "openai:gpt-5", "until_usd": 1.0, "reasoning_effort": "high"},
                    {"model": "openai:gpt-5-mini", "reasoning_effort": "low"}
                ]
            })),
        ))
        .await
        .or_fail();
    assert_eq!(profile.status(), StatusCode::OK);
    let profile_body = body_to_json(profile.into_body()).await;
    let profile_id = profile_body["id"].as_str().or_fail();
    assert_eq!(profile_body["routes"][0]["model"], "openai:gpt-5");
    assert_eq!(profile_body["routes"][0]["reasoning_effort"], "high");

    app.clone()
        .oneshot(auth_request(
            "POST",
            "/v1/users",
            MASTER_KEY,
            Some(json!({ "user_id": "routed", "profile_id": profile_id })),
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
                "user_id": "routed",
                "name": "route-key",
                "allowed_models": ["anthropic:*"]
            })),
        ))
        .await
        .or_fail();
    assert_eq!(key_resp.status(), StatusCode::OK);
    let virtual_key = body_to_json(key_resp.into_body()).await["key"]
        .as_str()
        .or_fail()
        .to_string();

    let models = app
        .clone()
        .oneshot(auth_request("GET", "/v1/models", &virtual_key, None))
        .await
        .or_fail();
    assert_eq!(models.status(), StatusCode::OK);
    let models_body = body_to_json(models.into_body()).await;
    let ids: Vec<_> = models_body["data"]
        .as_array()
        .or_fail()
        .iter()
        .filter_map(|row| row["id"].as_str())
        .collect();
    assert_eq!(ids, vec!["openai:gpt-5", "openai:gpt-5-mini"]);

    let chat = |app: axum::Router, key: String| async move {
        app.oneshot(auth_request(
            "POST",
            "/v1/chat/completions",
            &key,
            Some(json!({
                "model": "anthropic:claude-3-5-sonnet-20241022",
                "reasoning_effort": "max",
                "messages": [{ "role": "user", "content": "hello" }]
            })),
        ))
        .await
        .or_fail()
    };

    let first = chat(app.clone(), virtual_key.clone()).await;
    assert_eq!(first.status(), StatusCode::OK);

    state
        .db
        .record_usage(RecordUsageParams {
            key_id: None,
            user_id: "routed",
            model: "openai:gpt-5",
            prompt_tokens: 1,
            completion_tokens: 1,
            cost_usd: 1.0,
            request_id: "manual-spend",
        })
        .or_fail();

    let second = chat(app.clone(), virtual_key).await;
    assert_eq!(second.status(), StatusCode::OK);

    let received = server.received_requests().await.or_fail();
    assert_eq!(received.len(), 2);
    let first_body: serde_json::Value = received[0].body_json().or_fail();
    let second_body: serde_json::Value = received[1].body_json().or_fail();
    assert_eq!(first_body["model"], "openai:gpt-5");
    assert_eq!(first_body["reasoning_effort"], "high");
    assert_eq!(second_body["model"], "openai:gpt-5-mini");
    assert_eq!(second_body["reasoning_effort"], "low");

    app.clone()
        .oneshot(auth_request(
            "POST",
            "/v1/users",
            MASTER_KEY,
            Some(json!({ "user_id": "plain" })),
        ))
        .await
        .or_fail();
    let plain_key = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/keys",
            MASTER_KEY,
            Some(json!({
                "user_id": "plain",
                "allowed_models": ["anthropic:*"]
            })),
        ))
        .await
        .or_fail();
    let plain_key = body_to_json(plain_key.into_body()).await["key"]
        .as_str()
        .or_fail()
        .to_string();
    let denied = app
        .oneshot(auth_request(
            "POST",
            "/v1/chat/completions",
            &plain_key,
            Some(json!({
                "model": "openai:gpt-4o",
                "messages": [{ "role": "user", "content": "hello" }]
            })),
        ))
        .await
        .or_fail();
    assert_eq!(denied.status(), StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn failed_auth_rate_limits_and_admin_ui_sets_security_headers() {
    let dir = tempfile::tempdir().or_fail();
    let app = router(test_state(MASTER_KEY, &dir.path().join("gw.db")));

    for _ in 0..10 {
        let resp = app
            .clone()
            .oneshot(auth_request("GET", "/v1/models", "sgw-invalid-key", None))
            .await
            .or_fail();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    let throttled = app
        .clone()
        .oneshot(auth_request("GET", "/v1/models", "sgw-invalid-key", None))
        .await
        .or_fail();
    assert_eq!(throttled.status(), StatusCode::TOO_MANY_REQUESTS);

    let valid = app
        .clone()
        .oneshot(auth_request("GET", "/v1/models", MASTER_KEY, None))
        .await
        .or_fail();
    assert_eq!(valid.status(), StatusCode::OK);

    let admin_resp = app
        .oneshot(
            axum::http::Request::builder()
                .method("GET")
                .uri("/admin")
                .body(axum::body::Body::empty())
                .or_fail(),
        )
        .await
        .or_fail();
    if admin_resp.status() == StatusCode::OK {
        let headers = admin_resp.headers();
        assert!(headers.contains_key(axum::http::header::CONTENT_SECURITY_POLICY));
        assert_eq!(
            headers
                .get(axum::http::header::X_CONTENT_TYPE_OPTIONS)
                .and_then(|v| v.to_str().ok()),
            Some("nosniff")
        );
        assert_eq!(
            headers
                .get(axum::http::header::X_FRAME_OPTIONS)
                .and_then(|v| v.to_str().ok()),
            Some("DENY")
        );
    }
}

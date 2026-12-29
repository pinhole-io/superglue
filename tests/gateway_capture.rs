#![cfg(feature = "capture")]

use std::collections::HashSet;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use flate2::read::GzDecoder;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use superglue::fixture::Fixture as _;
use superglue::gateway::capture::CaptureConfig;
use superglue::gateway::{router, test_state_with_openai, test_state_with_openai_and_capture};

const MASTER_KEY: &str = "test-master-key-12345";

fn auth_request(method: &str, uri: &str, key: &str, body: Option<Value>) -> Request<Body> {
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

fn capture_config(spool_dir: PathBuf) -> CaptureConfig {
    CaptureConfig {
        s3_bucket: "test-capture-bucket".into(),
        s3_prefix: "gateway-capture".into(),
        spool_dir,
        rotate_bytes: 64 * 1024 * 1024,
        rotate_secs: 3600,
        max_response_bytes: 16 * 1024 * 1024,
        exclude_users: HashSet::new(),
        aws_region: Some("us-west-2".into()),
        s3_endpoint: Some("http://127.0.0.1:9".into()),
        encryption_public_key: None,
        decryption_private_key: None,
        s3_kms_key_id: None,
    }
}

fn read_spool_records(spool_dir: &Path) -> Vec<Value> {
    let mut records = Vec::new();
    let Ok(entries) = fs::read_dir(spool_dir) else {
        return records;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".ndjson.gz"))
        {
            continue;
        }
        let file = fs::File::open(&path).or_fail_with("open spool");
        let mut decoder = GzDecoder::new(file);
        let mut body = String::new();
        if decoder.read_to_string(&mut body).is_err() {
            continue;
        }
        for line in body.lines().filter(|l| !l.trim().is_empty()) {
            records.push(serde_json::from_str(line).or_fail_with("parse capture ndjson"));
        }
    }
    records
}

async fn setup_user_and_key(app: &axum::Router) -> String {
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
                "allowed_models": ["openai:gpt-4o-mini", "openai:gpt-5.6-luna"]
            })),
        ))
        .await
        .or_fail();
    assert_eq!(key_resp.status(), StatusCode::OK);
    let bytes = key_resp.into_body().collect().await.or_fail().to_bytes();
    serde_json::from_slice::<Value>(&bytes).or_fail()["key"]
        .as_str()
        .or_fail()
        .to_string()
}

#[tokio::test]
async fn capture_disabled_when_not_configured() {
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
    assert!(state.capture.is_none());
    let app = router(state.clone());
    let virtual_key = setup_user_and_key(&app).await;
    let resp = app
        .clone()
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
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn capture_records_non_streaming_chat_completion() {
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
    let spool_dir = dir.path().join("spool");
    let state = test_state_with_openai_and_capture(
        MASTER_KEY,
        &dir.path().join("gw.db"),
        &server.uri(),
        "sk-test",
        capture_config(spool_dir.clone()),
    )
    .await;
    let app = router(state.clone());
    let virtual_key = setup_user_and_key(&app).await;
    let resp = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/chat/completions",
            &virtual_key,
            Some(json!({
                "model": "openai:gpt-4o-mini",
                "messages": [{ "role": "user", "content": "hello capture" }]
            })),
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::OK);

    drop(app);
    drop(state);
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
    let records = read_spool_records(&spool_dir);
    assert_eq!(records.len(), 1);
    assert_eq!(records[0]["api"], "chat_completions");
    assert_eq!(records[0]["stream"], false);
    assert_eq!(records[0]["user_id"], "user-1");
    assert_eq!(
        records[0]["request"]["messages"][0]["content"],
        "hello capture"
    );
    assert!(records[0]["response"].is_object());
}

#[tokio::test]
async fn capture_records_streaming_responses_with_raw_sse() {
    let server = MockServer::start().await;
    let sse = "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\nevent: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":3,\"output_tokens\":2,\"total_tokens\":5}}}\n\n";
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse),
        )
        .mount(&server)
        .await;

    let dir = tempfile::tempdir().or_fail();
    let spool_dir = dir.path().join("spool");
    let state = test_state_with_openai_and_capture(
        MASTER_KEY,
        &dir.path().join("gw.db"),
        &server.uri(),
        "sk-test",
        capture_config(spool_dir.clone()),
    )
    .await;
    let app = router(state.clone());
    let virtual_key = setup_user_and_key(&app).await;
    let resp = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/responses",
            &virtual_key,
            Some(json!({
                "model": "openai:gpt-5.6-luna",
                "input": "stream me",
                "stream": true
            })),
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::OK);
    let _ = resp.into_body().collect().await.or_fail();

    drop(app);
    drop(state);
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
    let records = read_spool_records(&spool_dir);
    assert_eq!(records.len(), 1);
    assert_eq!(records[0]["api"], "responses");
    assert_eq!(records[0]["stream"], true);
    assert_eq!(records[0]["request"]["input"], "stream me");
    let sse_events = records[0]["sse"].as_array().or_fail_with("sse array");
    assert!(!sse_events.is_empty());
    assert!(
        sse_events
            .iter()
            .any(|v| v.as_str().or_fail().contains("output_text.delta"))
    );
}

#[tokio::test]
async fn capture_excludes_configured_users() {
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
            "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
        })))
        .mount(&server)
        .await;

    let dir = tempfile::tempdir().or_fail();
    let spool_dir = dir.path().join("spool");
    let mut cfg = capture_config(spool_dir.clone());
    cfg.exclude_users.insert("user-1".into());
    let state = test_state_with_openai_and_capture(
        MASTER_KEY,
        &dir.path().join("gw.db"),
        &server.uri(),
        "sk-test",
        cfg,
    )
    .await;
    let app = router(state.clone());
    let virtual_key = setup_user_and_key(&app).await;
    let resp = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/chat/completions",
            &virtual_key,
            Some(json!({
                "model": "openai:gpt-4o-mini",
                "messages": [{ "role": "user", "content": "skip" }]
            })),
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::OK);
    drop(app);
    drop(state);
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
    assert!(read_spool_records(&spool_dir).is_empty());
}

#[tokio::test]
async fn capture_admin_status_when_disabled() {
    let dir = tempfile::tempdir().or_fail();
    let state = test_state_with_openai(
        MASTER_KEY,
        &dir.path().join("gw.db"),
        "http://127.0.0.1:9",
        "sk-test",
    );
    let app = router(state);
    let resp = app
        .oneshot(auth_request("GET", "/v1/capture/status", MASTER_KEY, None))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = resp.into_body().collect().await.or_fail().to_bytes();
    let body: Value = serde_json::from_slice(&bytes).or_fail();
    assert_eq!(body["enabled"], false);
}

#[tokio::test]
async fn capture_admin_list_and_detail_from_spool() {
    let dir = tempfile::tempdir().or_fail();
    let spool_dir = dir.path().join("spool");
    std::fs::create_dir_all(&spool_dir).or_fail();
    let record = json!({
        "schema": 1,
        "request_id": "req-admin-1",
        "ts_start": "2026-08-06T12:00:00Z",
        "duration_ms": 42,
        "user_id": "user-1",
        "api": "chat_completions",
        "model_requested": "openai:gpt-4o-mini",
        "model_resolved": "gpt-4o-mini",
        "stream": false,
        "request": {"model": "openai:gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
        "response": {"choices": []},
        "sse": [],
        "sse_truncated": false,
        "usage": {"prompt_tokens": 3, "completion_tokens": 1},
        "cost_usd": 0.0001
    });
    let path = spool_dir.join("gateway-admin-test.ndjson.gz");
    {
        use std::io::Write;
        let file = std::fs::File::create(&path).or_fail();
        let mut encoder = flate2::write::GzEncoder::new(file, flate2::Compression::default());
        let mut line = serde_json::to_vec(&record).or_fail();
        line.push(b'\n');
        encoder.write_all(&line).or_fail();
        encoder.finish().or_fail();
    }

    let state = test_state_with_openai_and_capture(
        MASTER_KEY,
        &dir.path().join("gw.db"),
        "http://127.0.0.1:9",
        "sk-test",
        capture_config(spool_dir),
    )
    .await;
    let app = router(state);

    let status_resp = app
        .clone()
        .oneshot(auth_request("GET", "/v1/capture/status", MASTER_KEY, None))
        .await
        .or_fail();
    assert_eq!(status_resp.status(), StatusCode::OK);
    let status: Value =
        serde_json::from_slice(&status_resp.into_body().collect().await.or_fail().to_bytes())
            .or_fail();
    assert_eq!(status["enabled"], true);
    assert!(status["stats"]["pending_spool_files"].as_u64().or_fail() >= 1);

    let list_resp = app
        .clone()
        .oneshot(auth_request(
            "GET",
            "/v1/capture/records?from=2026-08-06T00:00:00Z&to=2026-08-06T23:59:59Z",
            MASTER_KEY,
            None,
        ))
        .await
        .or_fail();
    assert_eq!(list_resp.status(), StatusCode::OK);
    let list: Value =
        serde_json::from_slice(&list_resp.into_body().collect().await.or_fail().to_bytes())
            .or_fail();
    assert_eq!(list["records"].as_array().or_fail().len(), 1);
    assert_eq!(list["records"][0]["request_id"], "req-admin-1");

    let detail_resp = app
        .clone()
        .oneshot(auth_request(
            "GET",
            "/v1/capture/records/req-admin-1?from=2026-08-06T00:00:00Z&to=2026-08-06T23:59:59Z",
            MASTER_KEY,
            None,
        ))
        .await
        .or_fail();
    assert_eq!(detail_resp.status(), StatusCode::OK);
    let detail: Value =
        serde_json::from_slice(&detail_resp.into_body().collect().await.or_fail().to_bytes())
            .or_fail();
    assert_eq!(detail["record"]["request_id"], "req-admin-1");
    assert_eq!(detail["record"]["request"]["messages"][0]["content"], "hi");
}

#[tokio::test]
async fn capture_envelope_encrypts_spool_and_decrypts_in_admin() {
    use superglue::gateway::capture::CaptureKeyPair;

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "cmpl-enc",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": "secret reply" },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15 }
        })))
        .mount(&server)
        .await;

    let kp = CaptureKeyPair::generate().or_fail();
    let dir = tempfile::tempdir().or_fail();
    let spool_dir = dir.path().join("spool");
    let mut cfg = capture_config(spool_dir.clone());
    cfg.encryption_public_key = Some(kp.public_key.clone());
    cfg.decryption_private_key = Some(kp.private_key.clone());

    let state = test_state_with_openai_and_capture(
        MASTER_KEY,
        &dir.path().join("gw.db"),
        &server.uri(),
        "sk-test",
        cfg,
    )
    .await;
    let app = router(state.clone());
    let virtual_key = setup_user_and_key(&app).await;
    let resp = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/chat/completions",
            &virtual_key,
            Some(json!({
                "model": "openai:gpt-4o-mini",
                "messages": [{ "role": "user", "content": "classified prompt" }]
            })),
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::OK);

    // Drop sink/state so writer flushes, rotates, seals to .sgc1, and deletes plaintext .ndjson.gz.
    drop(app);
    drop(state);
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;

    let entries: Vec<PathBuf> = fs::read_dir(&spool_dir)
        .or_fail()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    assert!(
        entries
            .iter()
            .any(|p| p.to_string_lossy().ends_with(".ndjson.gz.sgc1")),
        "expected sealed .sgc1 spool file on disk, got {entries:?}"
    );
    assert!(
        !entries
            .iter()
            .any(|p| p.to_string_lossy().ends_with(".ndjson.gz")),
        "plaintext .ndjson.gz should have been removed after sealing: {entries:?}"
    );

    // Confirm admin decryption reads the sealed .sgc1 spool file cleanly.
    let mut admin_cfg = capture_config(spool_dir);
    admin_cfg.encryption_public_key = Some(kp.public_key);
    admin_cfg.decryption_private_key = Some(kp.private_key);
    let admin_state = test_state_with_openai_and_capture(
        MASTER_KEY,
        &dir.path().join("gw-admin.db"),
        &server.uri(),
        "sk-test",
        admin_cfg,
    )
    .await;
    let admin_app = router(admin_state);
    let list_resp = admin_app
        .oneshot(auth_request("GET", "/v1/capture/records", MASTER_KEY, None))
        .await
        .or_fail();
    assert_eq!(list_resp.status(), StatusCode::OK);
    let list: Value =
        serde_json::from_slice(&list_resp.into_body().collect().await.or_fail().to_bytes())
            .or_fail();
    assert_eq!(list["records"].as_array().or_fail().len(), 1);
    assert_eq!(list["records"][0]["user_id"], "user-1");
}

#[tokio::test]
async fn capture_sync_requires_master_key_and_enabled_capture() {
    let dir = tempfile::tempdir().or_fail();
    let state = test_state_with_openai(
        MASTER_KEY,
        &dir.path().join("gw.db"),
        "http://127.0.0.1:9",
        "sk-test",
    );
    let app = router(state);
    let missing = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/capture/sync")
                .body(Body::empty())
                .or_fail(),
        )
        .await
        .or_fail();
    assert_eq!(missing.status(), StatusCode::UNAUTHORIZED);

    let disabled = app
        .oneshot(auth_request("POST", "/v1/capture/sync", MASTER_KEY, None))
        .await
        .or_fail();
    assert_eq!(disabled.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn capture_sync_seals_the_open_spool() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "cmpl-sync",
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
    let spool_dir = dir.path().join("spool");
    let state = test_state_with_openai_and_capture(
        MASTER_KEY,
        &dir.path().join("gw.db"),
        &server.uri(),
        "sk-test",
        capture_config(spool_dir.clone()),
    )
    .await;
    let app = router(state);
    let virtual_key = setup_user_and_key(&app).await;
    let resp = app
        .clone()
        .oneshot(auth_request(
            "POST",
            "/v1/chat/completions",
            &virtual_key,
            Some(json!({
                "model": "openai:gpt-4o-mini",
                "messages": [{ "role": "user", "content": "sync me" }]
            })),
        ))
        .await
        .or_fail();
    assert_eq!(resp.status(), StatusCode::OK);

    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
    let sync_resp = app
        .clone()
        .oneshot(auth_request("POST", "/v1/capture/sync", MASTER_KEY, None))
        .await
        .or_fail();
    assert_eq!(sync_resp.status(), StatusCode::OK);
    let sync: Value =
        serde_json::from_slice(&sync_resp.into_body().collect().await.or_fail().to_bytes())
            .or_fail();
    assert_eq!(sync["rotated"], true);
    assert_eq!(sync["status"]["enabled"], true);

    let records = read_spool_records(&spool_dir);
    assert_eq!(records.len(), 1);
    assert_eq!(records[0]["request"]["messages"][0]["content"], "sync me");

    let list_resp = app
        .oneshot(auth_request("GET", "/v1/capture/records", MASTER_KEY, None))
        .await
        .or_fail();
    assert_eq!(list_resp.status(), StatusCode::OK);
    let list: Value =
        serde_json::from_slice(&list_resp.into_body().collect().await.or_fail().to_bytes())
            .or_fail();
    assert_eq!(list["records"].as_array().or_fail().len(), 1);
}

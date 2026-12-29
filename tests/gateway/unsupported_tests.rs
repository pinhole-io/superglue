use super::*;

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

use super::*;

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

use super::*;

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

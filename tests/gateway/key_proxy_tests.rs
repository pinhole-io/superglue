use super::*;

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

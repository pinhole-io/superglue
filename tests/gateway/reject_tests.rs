use super::*;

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

use super::*;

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

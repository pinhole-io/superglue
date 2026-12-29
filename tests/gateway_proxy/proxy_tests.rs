use super::*;

#[tokio::test]
async fn proxy_without_api_key_omits_authorization() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_completion("llama3.1")))
        .mount(&server)
        .await;

    let dir = tempfile::tempdir().or_fail();
    let app = router(test_state(MASTER_KEY, &dir.path().join("gw.db")));
    create_user(&app, "alice").await;
    create_proxy(&app, "homelab", &server.uri(), None).await;
    let key = create_virtual_key(&app, "alice", &["homelab:llama3.1"]).await;

    let response = app
        .oneshot(auth_request(
            "POST",
            "/v1/chat/completions",
            &key,
            Some(json!({
                "model": "homelab:llama3.1",
                "messages": [{ "role": "user", "content": "hi" }]
            })),
        ))
        .await
        .or_fail();
    assert_eq!(response.status(), StatusCode::OK);
    let requests = server.received_requests().await.or_fail();
    assert!(requests[0].headers.get("authorization").is_none());
}

#[tokio::test]
async fn proxy_redirect_is_not_followed() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(302)
                .insert_header("location", format!("{}/stolen", server.uri())),
        )
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/stolen"))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_completion("llama")))
        .expect(0)
        .mount(&server)
        .await;

    let dir = tempfile::tempdir().or_fail();
    let app = router(test_state(MASTER_KEY, &dir.path().join("gw.db")));
    create_user(&app, "alice").await;
    create_proxy(&app, "homelab", &server.uri(), Some(PROXY_KEY)).await;
    let key = create_virtual_key(&app, "alice", &["homelab:*"]).await;

    let response = app
        .oneshot(auth_request(
            "POST",
            "/v1/chat/completions",
            &key,
            Some(json!({
                "model": "homelab:llama3.1",
                "messages": [{ "role": "user", "content": "hi" }]
            })),
        ))
        .await
        .or_fail();
    assert_ne!(response.status(), StatusCode::OK);
    let requests = server.received_requests().await.or_fail();
    assert!(
        requests
            .iter()
            .all(|request| request.url.path() != "/stolen")
    );
}

#[tokio::test]
async fn proxy_model_list_prefixes_upstream_ids() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{ "id": "llama3.1", "object": "model" }]
        })))
        .mount(&server)
        .await;

    let dir = tempfile::tempdir().or_fail();
    let app = router(test_state_with_openai(
        MASTER_KEY,
        &dir.path().join("gw.db"),
        &server.uri(),
        "sk-builtin",
    ));
    create_proxy(&app, "homelab", &server.uri(), Some(PROXY_KEY)).await;

    let response = app
        .oneshot(auth_request("GET", "/v1/models", MASTER_KEY, None))
        .await
        .or_fail();
    assert_eq!(response.status(), StatusCode::OK);
    let body = body_json(response.into_body()).await;
    let ids: Vec<&str> = body["data"]
        .as_array()
        .or_fail()
        .iter()
        .filter_map(|row| row["id"].as_str())
        .collect();
    assert!(ids.contains(&"homelab:llama3.1"), "{ids:?}");
}

#[tokio::test]
async fn disabled_proxy_returns_403() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_completion("llama3.1")))
        .expect(0)
        .mount(&server)
        .await;

    let dir = tempfile::tempdir().or_fail();
    let app = router(test_state(MASTER_KEY, &dir.path().join("gw.db")));
    create_user(&app, "alice").await;
    create_proxy(&app, "homelab", &server.uri(), Some(PROXY_KEY)).await;
    let updated = app
        .clone()
        .oneshot(auth_request(
            "PATCH",
            "/v1/proxy-providers/homelab",
            MASTER_KEY,
            Some(json!({ "enabled": false })),
        ))
        .await
        .or_fail();
    assert_eq!(updated.status(), StatusCode::OK);
    let key = create_virtual_key(&app, "alice", &["homelab:*"]).await;

    let response = app
        .oneshot(auth_request(
            "POST",
            "/v1/chat/completions",
            &key,
            Some(json!({
                "model": "homelab:llama3.1",
                "messages": [{ "role": "user", "content": "hi" }]
            })),
        ))
        .await
        .or_fail();
    assert_eq!(response.status(), StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn proxy_admin_list_returns_a_suffix_and_not_the_key() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{ "id": "llama3.1", "object": "model" }]
        })))
        .mount(&server)
        .await;

    let dir = tempfile::tempdir().or_fail();
    let app = router(test_state_with_openai(
        MASTER_KEY,
        &dir.path().join("gw.db"),
        &server.uri(),
        "sk-builtin",
    ));
    create_proxy(&app, "homelab", &server.uri(), Some(PROXY_KEY)).await;

    let response = app
        .clone()
        .oneshot(auth_request("GET", "/v1/proxy-providers", MASTER_KEY, None))
        .await
        .or_fail();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = response.into_body().collect().await.or_fail().to_bytes();
    let text = String::from_utf8(bytes.to_vec()).or_fail();
    assert!(!text.contains(PROXY_KEY));
    assert!(text.contains("...zzz9"));

    let providers = app
        .oneshot(auth_request("GET", "/v1/providers", MASTER_KEY, None))
        .await
        .or_fail();
    let listed = body_json(providers.into_body()).await;
    let proxy = listed["providers"]
        .as_array()
        .or_fail()
        .iter()
        .find(|row| row["id"] == "homelab")
        .or_fail();
    assert_eq!(proxy["kind"], "proxy");
    assert_eq!(proxy["key_suffix"], "...zzz9");
    assert!(!listed.to_string().contains(PROXY_KEY));
}

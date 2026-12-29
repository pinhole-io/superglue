use super::*;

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

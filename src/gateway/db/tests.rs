use super::*;

use crate::fixture::{Fixture as _, FixtureError as _};

#[test]
fn migrations_and_user_key_flow() {
    let dir = tempfile::tempdir().or_fail();
    let path = dir.path().join("test.db");
    let db = Database::open(&path).or_fail();
    db.create_user("user-1", Some("Alice"), None).or_fail();
    let key = db
        .create_api_key(Some("test"), "user-1", &["openai:*".into()], None, None)
        .or_fail();
    assert!(key.plaintext_key.starts_with("sgw-"));
    let auth = hash_key(&key.plaintext_key);
    let found = db.lookup_api_key_by_hash(&auth).or_fail().or_fail();
    assert_eq!(found.user_id, "user-1");
}

#[test]
fn opens_with_concurrent_write_pragmas() {
    let dir = tempfile::tempdir().or_fail();
    let db = Database::open(dir.path().join("test.db")).or_fail();
    let conn = db.lock().or_fail();
    let busy_timeout: i64 = conn
        .pragma_query_value(None, "busy_timeout", |row| row.get(0))
        .or_fail();
    let synchronous: i64 = conn
        .pragma_query_value(None, "synchronous", |row| row.get(0))
        .or_fail();
    let temp_store: i64 = conn
        .pragma_query_value(None, "temp_store", |row| row.get(0))
        .or_fail();
    assert_eq!(busy_timeout, 5_000);
    assert_eq!(synchronous, 1);
    assert_eq!(temp_store, 2);
}

#[test]
fn update_api_key_merges_metadata_when_existing_is_null() {
    let dir = tempfile::tempdir().or_fail();
    let db = Database::open(dir.path().join("test.db")).or_fail();
    db.create_user("user-1", None, None).or_fail();
    let key = db
        .create_api_key(Some("k1"), "user-1", &["openai:*".into()], None, None)
        .or_fail();
    let updated = db
        .update_api_key(
            &key.id,
            None,
            Some(&["openai:*".into(), "anthropic:*".into()]),
            None,
            Some(Some(
                serde_json::json!({ "max_reasoning_effort": "medium" }),
            )),
        )
        .or_fail();
    assert!(updated.allowed_models.contains(&"openai:*".to_string()));
    assert!(updated.allowed_models.contains(&"anthropic:*".to_string()));
    let meta: serde_json::Value =
        serde_json::from_str(updated.metadata_json.as_deref().or_fail()).or_fail();
    assert_eq!(meta["max_reasoning_effort"], "medium");
}

#[test]
fn delete_user_removes_keys() {
    let dir = tempfile::tempdir().or_fail();
    let path = dir.path().join("test.db");
    let db = Database::open(&path).or_fail();
    db.create_user("user-1", None, None).or_fail();
    db.create_api_key(Some("k1"), "user-1", &["openai:*".into()], None, None)
        .or_fail();
    db.create_api_key(Some("k2"), "user-1", &["anthropic:*".into()], None, None)
        .or_fail();
    assert_eq!(db.delete_user("user-1").or_fail(), 2);
    assert!(!db.user_exists("user-1").or_fail());
    assert!(db.list_api_keys().or_fail().is_empty());
}

#[test]
fn prepare_user_budget_is_read_only_when_reset_is_not_due() {
    let dir = tempfile::tempdir().or_fail();
    let db = Database::open(dir.path().join("test.db")).or_fail();
    let budget = db.create_budget(10.0, 86_400, true).or_fail();
    let profile = db
        .create_profile(CreateProfileParams {
            name: "budgeted",
            description: None,
            allowed_models: &["openai:*".into()],
            routes: &[],
            budget_id: Some(&budget.id),
            max_reasoning_effort: None,
            enabled: true,
        })
        .or_fail();
    db.create_user("user-1", None, Some(&profile.id)).or_fail();
    db.record_usage(RecordUsageParams {
        key_id: None,
        user_id: "user-1",
        model: "openai:gpt-4o-mini",
        prompt_tokens: 10,
        completion_tokens: 5,
        cost_usd: 0.25,
        request_id: "req-1",
    })
    .or_fail();
    let before = db.get_user("user-1").or_fail().or_fail();
    let (enforce, max_budget, spend) = db.prepare_user_budget("user-1").or_fail();
    assert!(enforce);
    assert_eq!(max_budget, 10.0);
    assert_eq!(spend, 0.25);
    let after = db.get_user("user-1").or_fail().or_fail();
    assert_eq!(after.spend, before.spend);
    assert_eq!(after.next_budget_reset_at, before.next_budget_reset_at);
    assert!(
        db.list_budget_reset_logs(Some("user-1"), 10)
            .or_fail()
            .is_empty()
    );
}

#[test]
fn prepare_user_budget_resets_when_window_is_past() {
    let dir = tempfile::tempdir().or_fail();
    let db = Database::open(dir.path().join("test.db")).or_fail();
    let budget = db.create_budget(10.0, 86_400, true).or_fail();
    let profile = db
        .create_profile(CreateProfileParams {
            name: "budgeted",
            description: None,
            allowed_models: &["openai:*".into()],
            routes: &[],
            budget_id: Some(&budget.id),
            max_reasoning_effort: None,
            enabled: true,
        })
        .or_fail();
    db.create_user("user-1", None, Some(&profile.id)).or_fail();
    db.record_usage(RecordUsageParams {
        key_id: None,
        user_id: "user-1",
        model: "openai:gpt-4o-mini",
        prompt_tokens: 10,
        completion_tokens: 5,
        cost_usd: 0.25,
        request_id: "req-1",
    })
    .or_fail();
    {
        let conn = db.lock().or_fail();
        conn.execute(
            "UPDATE users SET next_budget_reset_at = ?1 WHERE id = ?2",
            params!["2000-01-01T00:00:00+00:00", "user-1"],
        )
        .or_fail();
    }
    let (enforce, max_budget, spend) = db.prepare_user_budget("user-1").or_fail();
    assert!(enforce);
    assert_eq!(max_budget, 10.0);
    assert_eq!(spend, 0.0);
    let after = db.get_user("user-1").or_fail().or_fail();
    assert_eq!(after.spend, 0.0);
    assert_ne!(
        after.next_budget_reset_at.as_deref(),
        Some("2000-01-01T00:00:00+00:00")
    );
    assert_eq!(
        db.list_budget_reset_logs(Some("user-1"), 10)
            .or_fail()
            .len(),
        1
    );
}

#[test]
fn profile_assign_sets_user_budget_and_key_can_inherit() {
    let dir = tempfile::tempdir().or_fail();
    let db = Database::open(dir.path().join("test.db")).or_fail();
    let budget = db.create_budget(25.0, 86_400, true).or_fail();
    let profile = db
        .create_profile(CreateProfileParams {
            name: "default",
            description: Some("Default profile"),
            allowed_models: &["openai:*".into(), "anthropic:*".into()],
            routes: &[],
            budget_id: Some(&budget.id),
            max_reasoning_effort: Some("medium"),
            enabled: true,
        })
        .or_fail();
    let user = db
        .create_user("user-1", Some("Alice"), Some(&profile.id))
        .or_fail();
    assert_eq!(user.profile_id.as_deref(), Some(profile.id.as_str()));
    assert_eq!(user.budget_id.as_deref(), Some(budget.id.as_str()));

    let inherited = db.enabled_profile_for_user("user-1").or_fail().or_fail();
    assert_eq!(inherited.allowed_models, profile.allowed_models);
    assert_eq!(inherited.max_reasoning_effort.as_deref(), Some("medium"));

    let budget2 = db.create_budget(50.0, 86_400, true).or_fail();
    db.update_profile(UpdateProfileParams {
        profile_id: &profile.id,
        name: None,
        description: None,
        allowed_models: None,
        routes: None,
        budget_id: Some(Some(budget2.id.as_str())),
        max_reasoning_effort: None,
        enabled: None,
    })
    .or_fail();
    let after = db.get_user("user-1").or_fail().or_fail();
    assert_eq!(after.budget_id.as_deref(), Some(budget2.id.as_str()));

    let cleared = db.delete_profile(&profile.id).or_fail();
    assert_eq!(cleared, 1);
    let cleared_user = db.get_user("user-1").or_fail().or_fail();
    assert!(cleared_user.profile_id.is_none());
    assert!(cleared_user.budget_id.is_none());
    assert!(db.enabled_profile_for_user("user-1").or_fail().is_none());
}

#[test]
fn profile_crud_list_and_disabled_reject() {
    let dir = tempfile::tempdir().or_fail();
    let db = Database::open(dir.path().join("test.db")).or_fail();
    let created = db
        .create_profile(CreateProfileParams {
            name: "team",
            description: None,
            allowed_models: &["openai:*".into()],
            routes: &[],
            budget_id: None,
            max_reasoning_effort: None,
            enabled: true,
        })
        .or_fail();
    let listed = db.list_profiles().or_fail();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].id, created.id);
    assert_eq!(listed[0].user_count, 0);

    db.update_profile(UpdateProfileParams {
        profile_id: &created.id,
        name: Some("team-v2"),
        description: None,
        allowed_models: None,
        routes: None,
        budget_id: None,
        max_reasoning_effort: None,
        enabled: Some(false),
    })
    .or_fail();
    let disabled = db.get_profile(&created.id).or_fail().or_fail();
    assert!(!disabled.enabled);
    assert_eq!(disabled.name, "team-v2");

    let err = db.create_user("u1", None, Some(&created.id)).err_or_fail();
    assert!(err.to_string().contains("disabled"));
}

fn budgeted_user(max_budget: f64) -> (tempfile::TempDir, Database) {
    let dir = tempfile::tempdir().or_fail();
    let db = Database::open(dir.path().join("test.db")).or_fail();
    let budget = db.create_budget(max_budget, 86_400, true).or_fail();
    let profile = db
        .create_profile(CreateProfileParams {
            name: "budgeted",
            description: None,
            allowed_models: &["openai:*".into()],
            routes: &[],
            budget_id: Some(&budget.id),
            max_reasoning_effort: None,
            enabled: true,
        })
        .or_fail();
    db.create_user("user-1", None, Some(&profile.id)).or_fail();
    (dir, db)
}

#[test]
fn second_reserve_returns_budget_exceeded() {
    let (_dir, db) = budgeted_user(0.01);
    db.reserve_budget("user-1", "req-a", 0.006).or_fail();
    let err = db.reserve_budget("user-1", "req-b", 0.006).err_or_fail();
    assert!(err.to_string().contains("exceeded budget"));
    assert!((db.user_reserved_usd("user-1").or_fail() - 0.006).abs() < 1e-9);
}

#[test]
fn settle_replaces_hold_with_actual_cost() {
    let (_dir, db) = budgeted_user(1.0);
    db.reserve_budget("user-1", "req-a", 0.20).or_fail();
    db.record_usage(RecordUsageParams {
        key_id: None,
        user_id: "user-1",
        model: "openai:gpt-4o-mini",
        prompt_tokens: 10,
        completion_tokens: 5,
        cost_usd: 0.05,
        request_id: "req-a",
    })
    .or_fail();
    let user = db.get_user("user-1").or_fail().or_fail();
    assert!((user.spend - 0.05).abs() < 1e-9);
    assert!(db.user_reserved_usd("user-1").or_fail().abs() < 1e-9);
}

#[test]
fn release_clears_hold_without_spend() {
    let (_dir, db) = budgeted_user(1.0);
    db.reserve_budget("user-1", "req-a", 0.20).or_fail();
    db.release_budget("req-a").or_fail();
    db.release_budget("req-a").or_fail();
    let user = db.get_user("user-1").or_fail().or_fail();
    assert_eq!(user.spend, 0.0);
    assert!(db.user_reserved_usd("user-1").or_fail().abs() < 1e-9);
}

#[test]
fn expired_reservation_does_not_count() {
    let (_dir, db) = budgeted_user(0.01);
    db.reserve_budget("user-1", "req-old", 0.009).or_fail();
    let stale =
        (chrono::Utc::now() - chrono::Duration::minutes(RESERVATION_TTL_MINUTES + 1)).to_rfc3339();
    db.set_reservation_created_at("req-old", &stale).or_fail();
    db.reserve_budget("user-1", "req-new", 0.009).or_fail();
    assert!((db.user_reserved_usd("user-1").or_fail() - 0.009).abs() < 1e-9);
}

#[test]
fn non_finite_cost_does_not_increase_spend() {
    let (_dir, db) = budgeted_user(1.0);
    db.record_usage(RecordUsageParams {
        key_id: None,
        user_id: "user-1",
        model: "openai:gpt-4o-mini",
        prompt_tokens: 1,
        completion_tokens: 1,
        cost_usd: f64::NAN,
        request_id: "req-nan",
    })
    .or_fail();
    let user = db.get_user("user-1").or_fail().or_fail();
    assert_eq!(user.spend, 0.0);
}

fn route_step(
    model: &str,
    until_usd: Option<f64>,
    reasoning_effort: Option<&str>,
) -> ProfileRouteStep {
    ProfileRouteStep {
        model: model.to_string(),
        until_usd,
        reasoning_effort: reasoning_effort.map(str::to_string),
    }
}

#[test]
fn select_route_step_follows_spend() {
    let routes = vec![
        route_step("openai:gpt-4o", Some(1.0), Some("high")),
        route_step("openai:gpt-4o-mini", None, Some("low")),
    ];
    assert_eq!(
        select_route_step(&routes, 0.0).or_fail().model,
        "openai:gpt-4o"
    );
    assert_eq!(
        select_route_step(&routes, 0.99).or_fail().model,
        "openai:gpt-4o"
    );
    assert_eq!(
        select_route_step(&routes, 1.0).or_fail().model,
        "openai:gpt-4o-mini"
    );
}

#[test]
fn select_route_step_rejects_spend_past_the_last_cap() {
    let routes = vec![
        route_step("openai:gpt-4o", Some(1.0), None),
        route_step("openai:gpt-4o-mini", Some(2.0), None),
    ];
    let err = select_route_step(&routes, 2.0).err_or_fail();
    assert!(err.to_string().contains("past the last route step"));
}

#[test]
fn profile_route_rejects_a_bad_step() {
    let dir = tempfile::tempdir().or_fail();
    let db = Database::open(dir.path().join("test.db")).or_fail();
    let err = db
        .create_profile(CreateProfileParams {
            name: "bad",
            description: None,
            allowed_models: &[],
            routes: &[route_step("openai:*", Some(1.0), None)],
            budget_id: None,
            max_reasoning_effort: None,
            enabled: true,
        })
        .err_or_fail();
    assert!(err.to_string().contains("exact provider:model"));

    let err = db
        .create_profile(CreateProfileParams {
            name: "bad-order",
            description: None,
            allowed_models: &[],
            routes: &[
                route_step("openai:gpt-4o", Some(2.0), None),
                route_step("openai:gpt-4o-mini", Some(1.0), None),
            ],
            budget_id: None,
            max_reasoning_effort: None,
            enabled: true,
        })
        .err_or_fail();
    assert!(err.to_string().contains("must increase"));
}

#[test]
fn active_chat_route_uses_user_spend() {
    let dir = tempfile::tempdir().or_fail();
    let db = Database::open(dir.path().join("test.db")).or_fail();
    let profile = db
        .create_profile(CreateProfileParams {
            name: "sliding",
            description: None,
            allowed_models: &[],
            routes: &[
                route_step("openai:gpt-4o", Some(1.0), Some("HIGH")),
                route_step("openai:gpt-4o-mini", None, Some("low")),
            ],
            budget_id: None,
            max_reasoning_effort: Some("medium"),
            enabled: true,
        })
        .or_fail();
    assert_eq!(profile.routes[0].reasoning_effort.as_deref(), Some("high"));
    db.create_user("user-1", None, Some(&profile.id)).or_fail();
    let key = db
        .create_api_key(Some("routed"), "user-1", &[], None, None)
        .or_fail();
    assert!(key.plaintext_key.starts_with("sgw-"));

    let first = db.active_chat_route("user-1").or_fail().or_fail();
    assert_eq!(first.model, "openai:gpt-4o");
    assert_eq!(first.reasoning_effort.as_deref(), Some("high"));
    assert_eq!(first.max_reasoning_effort.as_deref(), Some("medium"));

    db.record_usage(RecordUsageParams {
        key_id: None,
        user_id: "user-1",
        model: "openai:gpt-4o",
        prompt_tokens: 1,
        completion_tokens: 1,
        cost_usd: 1.0,
        request_id: "req-1",
    })
    .or_fail();
    let second = db.active_chat_route("user-1").or_fail().or_fail();
    assert_eq!(second.model, "openai:gpt-4o-mini");
}

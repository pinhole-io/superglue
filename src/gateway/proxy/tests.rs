use super::*;
use crate::fixture::{Fixture as _, FixtureError as _};
use crate::openai::ChatMessage;

#[test]
fn maps_chat_options() {
    let req = ChatCompletionRequest::new(
        "openai:gpt-4o-mini".into(),
        vec![ChatMessage::text("user", "hi")],
        None,
    );
    let opts = chat_options_from_request(&req, "req-1");
    assert_eq!(opts.model, "openai:gpt-4o-mini");
    assert_eq!(opts.request_id.as_deref(), Some("req-1"));
}

fn auth_with_models(models: &[&str]) -> AuthContext {
    AuthContext {
        key_id: Some("k1".into()),
        user_id: "user-1".into(),
        is_master: false,
        allowed_models: Some(models.iter().map(|model| (*model).to_string()).collect()),
        max_reasoning_effort: Some("high".into()),
    }
}

#[test]
fn route_reasoning_replaces_the_client_value_and_the_profile_cap_clamps_it() {
    let mut options = ChatOptions {
        model: "openai:gpt-4o".into(),
        reasoning_effort: Some("max".into()),
        ..ChatOptions::default()
    };
    apply_served_reasoning(
        &mut options,
        Some("xhigh"),
        Some("medium"),
        &auth_with_models(&["anthropic:*"]),
    );
    assert_eq!(options.reasoning_effort.as_deref(), Some("medium"));
}

#[test]
fn preflight_allows_a_routed_model_outside_the_key_allowlist() {
    let dir = tempfile::tempdir().or_fail();
    let db = Database::open(dir.path().join("route.db")).or_fail();
    db.create_user("user-1", None, None).or_fail();
    let auth = auth_with_models(&["anthropic:*"]);
    let denied = preflight(&db, &auth, "user-1", "openai:gpt-4o", "req-a", 0.0, false);
    assert!(denied.err_or_fail().to_string().contains("not allowed"));
    preflight(&db, &auth, "user-1", "openai:gpt-4o", "req-b", 0.0, true).or_fail();
}

#[tokio::test]
async fn preflight_async_rejects_disallowed_model_and_missing_prefix() {
    let dir = tempfile::tempdir().or_fail();
    let db = Database::open(dir.path().join("async_route.db")).or_fail();
    let auth = auth_with_models(&["anthropic:*"]);
    let bad_prefix = preflight_async(&db, &auth, "missing", "gpt-4o", "req-1", 0.0, false)
        .await
        .err()
        .or_fail_with("missing provider prefix should fail");
    assert!(bad_prefix.to_string().contains("provider:model"));
    let denied = preflight_async(&db, &auth, "missing", "openai:gpt-4o", "req-2", 0.0, false)
        .await
        .err()
        .or_fail_with("disallowed model should fail");
    assert!(denied.to_string().contains("not allowed"));
}

#[test]
fn fast_usage_scanner_handles_split_usage_and_delimiters() {
    let mut scanner = SseUsageFastScanner::default();
    let mut usage = None;
    let chunks: &[&[u8]] = &[
        b"data: {\"id\":\"c1\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n",
        b"\ndata: {\"id\":\"c2\",\"choices\":[{\"delta\":{\"content\":\"!\"}}]}\n\n",
        b"data: {\"id\":\"c3\",\"choices\":[],\"us",
        b"age\":{\"prompt_tokens\":11,\"completion_tokens\":5,\"total_tokens\":16}}\n\n",
        b"data: [DONE]\n\n",
    ];
    for chunk in chunks {
        scanner.push_chunk(chunk, true, |event| {
            let data = event.data.trim();
            if let Some(extracted) = extract_openai_chat_usage(data) {
                usage = Some(extracted.usage);
            }
            Ok::<_, std::convert::Infallible>(std::ops::ControlFlow::Continue(()))
        });
    }
    let u = usage.or_fail_with("usage extracted across split");
    assert_eq!(u.prompt_tokens, 11);
    assert_eq!(u.completion_tokens, 5);
}

#[test]
fn patched_proxy_completion_bytes_matches_prepare_chat_body() {
    let mut req = ChatCompletionRequest::new(
        "homelab:llama3".into(),
        vec![ChatMessage::text("user", "hi")],
        None,
    );
    req.reasoning_effort = Some("xhigh".into());
    req.extra.insert("top_k".into(), json!(40));
    let target = ProxyTarget {
        raw: "homelab:llama3".into(),
        wire_model: "llama3".into(),
        embedding: false,
        base_url: "http://127.0.0.1:8080".into(),
        api_key: None,
    };
    let auth = auth_with_models(&["homelab:*"]);
    let direct = encode_patched_proxy_completion(&req, &target, &auth).or_fail();
    let direct_val: Value = serde_json::from_slice(&direct).or_fail();

    let mut dom = serde_json::to_value(&req).or_fail();
    proxy_provider::prepare_chat_body(&mut dom, &target, &auth);
    assert_eq!(direct_val, dom);
}

use super::*;
use serde_json::json;

use crate::fixture::Fixture as _;

#[test]
fn slug_rejects_builtin_and_bad_shape() {
    assert_eq!(normalize_slug("Home-Lab").or_fail(), "home-lab");
    assert!(normalize_slug("openai").is_err());
    assert!(normalize_slug("9lab").is_err());
    assert!(normalize_slug("has space").is_err());
}

#[test]
fn base_url_allows_private_hosts_and_keeps_the_query() {
    assert_eq!(
        normalize_base_url("http://127.0.0.1:11434/v1/").or_fail(),
        "http://127.0.0.1:11434/v1"
    );
    assert_eq!(
        normalize_base_url("https://llm.internal/openai?api-version=1").or_fail(),
        "https://llm.internal/openai?api-version=1"
    );
    assert!(normalize_base_url("https://user:pass@host").is_err());
    assert!(normalize_base_url("https://host/path#frag").is_err());
    assert!(normalize_base_url("ftp://host").is_err());
}

#[test]
fn join_keeps_the_query_after_the_path() {
    assert_eq!(
        join_proxy_url("https://llm.internal/openai?api-version=1", "/v1/models"),
        "https://llm.internal/openai/v1/models?api-version=1"
    );
}

#[test]
fn chat_body_rewrites_the_model_and_clamps_effort() {
    let mut body = json!({
        "model": "homelab:llama3.1",
        "reasoning_effort": "xhigh"
    });
    let target = ProxyTarget {
        raw: "homelab:llama3.1".into(),
        wire_model: "llama3.1".into(),
        embedding: false,
        base_url: "http://127.0.0.1:11434".into(),
        api_key: None,
    };
    let auth = crate::gateway::auth::AuthContext {
        key_id: None,
        user_id: "alice".into(),
        is_master: false,
        allowed_models: Some(vec!["homelab:*".into()]),
        max_reasoning_effort: Some("high".into()),
    };
    prepare_chat_body(&mut body, &target, &auth);
    assert_eq!(body["model"], "llama3.1");
    assert_eq!(body["reasoning_effort"], "high");
}

#[test]
fn unknown_prefix_is_a_proxy_model() {
    assert!(is_proxy_model("homelab:llama3.1"));
    assert!(is_proxy_model("homelab:org/model:tag"));
    assert!(!is_proxy_model("openai:gpt-4o-mini"));
    assert!(!is_proxy_model("gpt-4o-mini"));
}

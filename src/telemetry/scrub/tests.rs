use super::*;

use crate::fixture::Fixture as _;

#[test]
fn sensitive_fields_cover_required_names() {
    for name in &["api_key", "authorization", "content", "arguments", "result"] {
        assert!(
            SENSITIVE_FIELDS.contains(name),
            "{name} should be in SENSITIVE_FIELDS"
        );
    }
}

#[test]
fn safe_fields_not_in_deny_list() {
    for name in &["model", "request_id", "rounds", "tool_name", "elapsed_ms"] {
        assert!(
            !SENSITIVE_FIELDS.contains(name),
            "{name} should NOT be in SENSITIVE_FIELDS"
        );
    }
}

#[test]
fn scrub_mode_redact_replaces_sensitive_value() {
    let rendered = scrub_value("api_key", &"secret-value", ScrubMode::Redact);
    assert_eq!(rendered, "[REDACTED]");
}

#[test]
fn scrub_mode_hash_produces_hash_prefix() {
    let rendered = scrub_value("api_key", &"secret-value", ScrubMode::Hash);
    assert!(
        rendered.starts_with("[HASH:"),
        "expected [HASH:...], got: {rendered}"
    );
    assert!(
        rendered.ends_with(']'),
        "expected closing ], got: {rendered}"
    );
    assert_eq!(
        rendered.len(),
        "[HASH:xxxxxxxx]".len(),
        "hash should be 8 hex digits"
    );
}

#[test]
fn scrub_mode_hash_is_deterministic() {
    let a = scrub_value("content", &"hello", ScrubMode::Hash);
    let b = scrub_value("content", &"hello", ScrubMode::Hash);
    assert_eq!(a, b, "same value must produce same hash");
}

#[test]
fn scrub_mode_hash_distinguishes_different_values() {
    let a = scrub_value("content", &"hello", ScrubMode::Hash);
    let b = scrub_value("content", &"world", ScrubMode::Hash);
    assert_ne!(
        a, b,
        "different values should (likely) produce different hashes"
    );
}

#[test]
fn scrub_mode_allow_passes_through_sensitive() {
    let rendered = scrub_value("api_key", &"my-secret", ScrubMode::Allow);
    assert!(
        rendered.contains("my-secret"),
        "Allow mode should not redact: {rendered}"
    );
}

#[test]
fn scrub_mode_non_sensitive_always_passes_through() {
    for mode in [ScrubMode::Redact, ScrubMode::Hash, ScrubMode::Allow] {
        let rendered = scrub_value("model", &"gpt-5.4-nano-2026-03-17", mode);
        assert!(
            rendered.contains("gpt-5.4-nano-2026-03-17"),
            "non-sensitive field should pass through in {mode:?}: {rendered}"
        );
    }
}

#[test]
fn scrub_mode_from_str_parses_all_variants() {
    assert_eq!("redact".parse(), Ok(ScrubMode::Redact));
    assert_eq!("REDACT".parse(), Ok(ScrubMode::Redact));
    assert_eq!("hash".parse(), Ok(ScrubMode::Hash));
    assert_eq!("allow".parse(), Ok(ScrubMode::Allow));
    assert!("unknown".parse::<ScrubMode>().is_err());
}

#[test]
fn scrub_fields_default_is_redact() {
    let sf = ScrubFields::default();
    assert_eq!(sf.0, ScrubMode::Redact);
}

#[test]
fn scrub_fields_is_non_empty() {
    assert!(!SENSITIVE_FIELDS.is_empty());
}

#[test]
fn scrub_json_fields_emits_parseable_object() {
    let mut values = std::collections::BTreeMap::<String, serde_json::Value>::new();
    values.insert(
        "model".into(),
        scrub_json_value(
            "model",
            serde_json::Value::String("gpt-5.6-luna".into()),
            ScrubMode::Redact,
        ),
    );
    values.insert(
        "api_key".into(),
        scrub_json_value(
            "api_key",
            serde_json::Value::String("secret".into()),
            ScrubMode::Redact,
        ),
    );
    let json = serde_json::to_string(&values).or_fail();
    let parsed: serde_json::Value = serde_json::from_str(&json).or_fail();
    assert!(parsed.is_object());
    assert_eq!(parsed["model"], "gpt-5.6-luna");
    assert_eq!(parsed["api_key"], "[REDACTED]");
}

#[test]
fn scrub_json_empty_is_object() {
    let values = std::collections::BTreeMap::<String, serde_json::Value>::new();
    let json = serde_json::to_string(&values).or_fail();
    assert_eq!(json, "{}");
    let parsed: serde_json::Value = serde_json::from_str(&json).or_fail();
    assert!(parsed.is_object());
}

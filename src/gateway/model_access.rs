//! Per-key model allowlist matching.

/// Returns true when `model` matches any glob pattern in `patterns`.
///
/// Patterns use `*` as a wildcard over the full model string (e.g. `openai:*`, `*`).
#[must_use]
pub fn is_allowed(model: &str, patterns: &[String]) -> bool {
    if patterns.is_empty() {
        return false;
    }
    patterns.iter().any(|pattern| glob_match(pattern, model))
}

/// Returns true when the caller has unrestricted model access (master key).
#[must_use]
pub fn is_unrestricted(allowed_models: &Option<Vec<String>>) -> bool {
    allowed_models.is_none()
}

fn glob_match(pattern: &str, value: &str) -> bool {
    if pattern == "*" {
        return true;
    }
    if !pattern.contains('*') {
        return pattern == value;
    }

    let trailing_star = pattern.ends_with('*');
    let mut parts = pattern.split('*').peekable();
    let Some(first) = parts.next() else {
        return true;
    };
    let mut rest = value;
    if !first.is_empty() {
        let Some(after) = rest.strip_prefix(first) else {
            return false;
        };
        rest = after;
    }

    while let Some(part) = parts.next() {
        if part.is_empty() {
            continue;
        }
        if parts.peek().is_none() && !trailing_star {
            return rest.ends_with(part);
        }
        let Some(idx) = rest.find(part) else {
            return false;
        };
        rest = &rest[idx + part.len()..];
    }
    true
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    /// Spec for `glob_match`: `*` matches any substring, other characters match
    /// literally, and the match covers the whole value.
    fn reference_glob(pattern: &[char], value: &[char]) -> bool {
        match pattern.split_first() {
            None => value.is_empty(),
            Some(('*', rest)) => (0..=value.len()).any(|skip| reference_glob(rest, &value[skip..])),
            Some((literal, rest)) => value
                .split_first()
                .is_some_and(|(ch, tail)| ch == literal && reference_glob(rest, tail)),
        }
    }

    /// A small alphabet makes partial matches common.
    fn glob_pattern() -> impl Strategy<Value = String> {
        "[ab:*é]{0,8}"
    }

    fn glob_value() -> impl Strategy<Value = String> {
        "[ab:é]{0,8}"
    }

    proptest! {
        #[test]
        fn empty_allowlist_denies_every_model(model in any::<String>()) {
            prop_assert!(!is_allowed(&model, &[]));
        }

        #[test]
        fn star_allows_every_model(model in any::<String>()) {
            prop_assert!(is_allowed(&model, &["*".to_string()]));
        }

        #[test]
        fn literal_pattern_matches_only_itself(
            pattern in glob_value(),
            value in glob_value(),
        ) {
            prop_assert_eq!(glob_match(&pattern, &value), pattern == value);
            prop_assert!(glob_match(&pattern, &pattern));
        }

        #[test]
        fn glob_match_follows_reference(pattern in glob_pattern(), value in glob_value()) {
            let pattern_chars: Vec<char> = pattern.chars().collect();
            let value_chars: Vec<char> = value.chars().collect();
            prop_assert_eq!(
                glob_match(&pattern, &value),
                reference_glob(&pattern_chars, &value_chars)
            );
        }

        #[test]
        fn allowlist_allows_when_any_pattern_matches(
            patterns in prop::collection::vec(glob_pattern(), 1..4),
            value in glob_value(),
        ) {
            let expected = patterns.iter().any(|pattern| {
                reference_glob(
                    &pattern.chars().collect::<Vec<_>>(),
                    &value.chars().collect::<Vec<_>>(),
                )
            });
            prop_assert_eq!(is_allowed(&value, &patterns), expected);
        }
    }

    #[test]
    fn only_missing_allowlist_is_unrestricted() {
        assert!(is_unrestricted(&None));
        assert!(!is_unrestricted(&Some(Vec::new())));
        assert!(!is_unrestricted(&Some(vec!["*".into()])));
    }

    #[test]
    fn exact_match() {
        assert!(is_allowed(
            "openai:gpt-4o-mini",
            &["openai:gpt-4o-mini".into()]
        ));
        assert!(!is_allowed("openai:gpt-4o", &["openai:gpt-4o-mini".into()]));
    }

    #[test]
    fn provider_wildcard() {
        assert!(is_allowed("openai:gpt-4o-mini", &["openai:*".into()]));
        assert!(!is_allowed("anthropic:claude", &["openai:*".into()]));
        assert!(is_allowed(
            "bedrock:openai.gpt-oss-120b-1:0",
            &["bedrock:*".into()]
        ));
        assert!(is_allowed(
            "bedrock:openai.gpt-oss-120b-1:0",
            &["bedrock:openai.gpt-oss-120b-1:0".into()]
        ));
    }

    #[test]
    fn bare_model_not_allowed() {
        assert!(!is_allowed("gpt-4o-mini", &["openai:*".into()]));
    }

    #[test]
    fn star_matches_all() {
        assert!(is_allowed("anything", &["*".into()]));
    }

    #[test]
    fn empty_patterns_deny() {
        assert!(!is_allowed("openai:gpt-4o-mini", &[]));
    }
}

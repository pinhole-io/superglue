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
    use super::*;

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

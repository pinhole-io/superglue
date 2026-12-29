use super::*;

// ---------------------------------------------------------------------------
// Built-in: PiiRedactGuardrail
// ---------------------------------------------------------------------------

pub(super) const PII_RAW_PATTERNS: [&str; 4] = [
    // email
    r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}",
    // US phone (various formats)
    r"(?-u:\b)(?:\+?1[ \t\r\n.\-]?)?\(?[0-9]{3}\)?[ \t\r\n.\-]?[0-9]{3}[ \t\r\n.\-]?[0-9]{4}(?-u:\b)",
    // SSN
    r"(?-u:\b)[0-9]{3}-[0-9]{2}-[0-9]{4}(?-u:\b)",
    // 16-digit credit card
    r"(?-u:\b)[0-9]{4}[ \t\r\n\-]?[0-9]{4}[ \t\r\n\-]?[0-9]{4}[ \t\r\n\-]?[0-9]{4}(?-u:\b)",
];

pub(super) static PII_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    PII_RAW_PATTERNS
        .iter()
        .filter_map(|p| {
            Regex::new(p)
                .map_err(|e| warn!("PII pattern compile error: {e}"))
                .ok()
        })
        .collect()
});

pub(super) static PII_REGEX_SET: LazyLock<Option<RegexSet>> = LazyLock::new(|| {
    RegexSet::new(PII_PATTERNS.iter().map(Regex::as_str))
        .map_err(|e| warn!("PII regex set compile error: {e}"))
        .ok()
});

// ---------------------------------------------------------------------------
// Built-in: SecretRedactGuardrail
// ---------------------------------------------------------------------------

/// Count of leading ASCII secret patterns that belong on the fast `RegexSet`.
pub(super) const SECRET_FAST_PATTERN_COUNT: usize = 6;

pub(super) const SECRET_RAW_PATTERNS: [&str; 9] = [
    // OpenAI / generic API keys
    r"(?-u:\b)sk-[a-zA-Z0-9]{20,}(?-u:\b)",
    r"(?-u:\b)sk-proj-[a-zA-Z0-9_-]{20,}(?-u:\b)",
    // AWS
    r"(?-u:\b)AKIA[0-9A-Z]{16}(?-u:\b)",
    // GitHub
    r"(?-u:\b)ghp_[a-zA-Z0-9]{36,}(?-u:\b)",
    r"(?-u:\b)github_pat_[a-zA-Z0-9_]{20,}(?-u:\b)",
    // Slack
    r"(?-u:\b)xox[baprs]-[a-zA-Z0-9-]{10,}(?-u:\b)",
    // Bearer tokens
    r"(?i)(?-u:\b)Bearer[ \t\r\n]+[A-Za-z0-9\-._~+/]+=*(?-u:\b)",
    // PEM private keys
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----",
    // api_key= style assignments
    r#"(?i)(api[_-]?key|secret|token|password)[ \t\r\n]*=[ \t\r\n]*[^\s&"']+"#,
];

pub(super) static SECRET_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    SECRET_RAW_PATTERNS
        .iter()
        .filter_map(|p| {
            Regex::new(p)
                .map_err(|e| warn!("secret pattern compile error: {e}"))
                .ok()
        })
        .collect()
});

/// Fast ASCII secret patterns. Case-insensitive and PEM patterns stay off this set
/// because a mixed `RegexSet` is slower than sequential scans on clean text.
pub(super) static SECRET_FAST_REGEX_SET: LazyLock<Option<RegexSet>> = LazyLock::new(|| {
    RegexSet::new(
        SECRET_PATTERNS
            .iter()
            .take(SECRET_FAST_PATTERN_COUNT)
            .map(Regex::as_str),
    )
    .map_err(|e| warn!("secret fast regex set compile error: {e}"))
    .ok()
});

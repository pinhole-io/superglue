use super::constants::{
    PII_PATTERNS, PII_REGEX_SET, SECRET_FAST_PATTERN_COUNT, SECRET_FAST_REGEX_SET, SECRET_PATTERNS,
};
use super::*;

pub(super) fn secret_content_may_match(
    patterns: &[Regex],
    fast_set: Option<&RegexSet>,
    content: &str,
) -> bool {
    let Some(fast_set) = fast_set else {
        return patterns.iter().any(|pat| pat.is_match(content));
    };
    if fast_set.is_match(content) {
        return true;
    }
    patterns
        .iter()
        .skip(SECRET_FAST_PATTERN_COUNT)
        .any(|pat| pat.is_match(content))
}

#[async_trait]
impl GuardrailHandler for BlocklistGuardrail {
    async fn check(&self, stage: GuardrailStage, content: &str) -> GuardrailOutcome {
        if !self.stages.contains(&stage) {
            return GuardrailOutcome::Allow(content.to_string());
        }
        match self.action {
            BlocklistAction::Block => {
                if let Some(set) = &self.regex_set {
                    if let Some(idx) = set.matches(content).into_iter().next() {
                        return GuardrailOutcome::Block(format!(
                            "matched blocklist pattern /{}/",
                            self.patterns[idx].as_str()
                        ));
                    }
                    return GuardrailOutcome::Allow(content.to_string());
                }
                for pat in &self.patterns {
                    if pat.is_match(content) {
                        return GuardrailOutcome::Block(format!(
                            "matched blocklist pattern /{}/",
                            pat.as_str()
                        ));
                    }
                }
                GuardrailOutcome::Allow(content.to_string())
            }
            BlocklistAction::Redact => GuardrailOutcome::Allow(redact_patterns_with_set(
                &self.patterns,
                self.regex_set.as_ref(),
                content,
            )),
        }
    }
}

// ---------------------------------------------------------------------------
// Built-in: MaxLengthGuardrail
// ---------------------------------------------------------------------------

/// Strategy when content exceeds the length limit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LengthStrategy {
    /// Silently truncate the content to the limit (character-level).
    Truncate,
    /// Reject the content — returns `GuardrailOutcome::Block`.
    Block,
}

/// Guardrail that enforces maximum character lengths on inputs and/or outputs.
pub struct MaxLengthGuardrail {
    pub(super) max_input_chars: Option<usize>,
    pub(super) max_output_chars: Option<usize>,
    pub(super) strategy: LengthStrategy,
}

impl MaxLengthGuardrail {
    pub fn new(
        max_input_chars: Option<usize>,
        max_output_chars: Option<usize>,
        strategy: LengthStrategy,
    ) -> Self {
        MaxLengthGuardrail {
            max_input_chars,
            max_output_chars,
            strategy,
        }
    }
}

#[async_trait]
impl GuardrailHandler for MaxLengthGuardrail {
    async fn check(&self, stage: GuardrailStage, content: &str) -> GuardrailOutcome {
        let limit = match stage {
            GuardrailStage::Input => self.max_input_chars,
            GuardrailStage::Output => self.max_output_chars,
        };
        let Some(max) = limit else {
            return GuardrailOutcome::Allow(content.to_string());
        };
        if content.len() <= max {
            return GuardrailOutcome::Allow(content.to_string());
        }
        match self.strategy {
            LengthStrategy::Truncate => {
                let truncated = match content.char_indices().nth(max) {
                    Some((idx, _)) => content[..idx].to_string(),
                    None => content.to_string(),
                };
                GuardrailOutcome::Allow(truncated)
            }
            LengthStrategy::Block => GuardrailOutcome::Block(format!(
                "content length {} exceeds limit of {} chars",
                content.len(),
                max
            )),
        }
    }
}

/// Guardrail that automatically redacts common PII patterns (emails, US phone
/// numbers, SSNs, credit card numbers) by replacing them with `[REDACTED]`.
///
/// This is always an allow-with-transform guardrail — it never blocks.
pub struct PiiRedactGuardrail {
    pub(super) patterns: &'static [Regex],
    pub(super) regex_set: Option<&'static RegexSet>,
    pub(super) stages: HashSet<GuardrailStage>,
}

impl PiiRedactGuardrail {
    /// Build a PII redaction guardrail with the default pattern set.
    pub fn new() -> Self {
        let mut stages = HashSet::new();
        stages.insert(GuardrailStage::Input);
        stages.insert(GuardrailStage::Output);
        PiiRedactGuardrail {
            patterns: PII_PATTERNS.as_slice(),
            regex_set: PII_REGEX_SET.as_ref(),
            stages,
        }
    }

    pub fn for_stages(mut self, stages: impl IntoIterator<Item = GuardrailStage>) -> Self {
        self.stages = stages.into_iter().collect();
        self
    }
}

impl Default for PiiRedactGuardrail {
    fn default() -> Self {
        Self::new()
    }
}

pub(super) fn pii_has_numeric_candidate(bytes: &[u8]) -> bool {
    let mut digits = 0u32;
    for &b in bytes {
        if b.is_ascii_digit() {
            digits += 1;
            if digits >= 9 {
                return true;
            }
        } else if !matches!(
            b,
            b' ' | b'\t' | b'\r' | b'\n' | b'-' | b'.' | b'(' | b')' | b'+'
        ) {
            digits = 0;
        }
    }
    false
}

#[async_trait]
impl GuardrailHandler for PiiRedactGuardrail {
    async fn check(&self, stage: GuardrailStage, content: &str) -> GuardrailOutcome {
        if !self.stages.contains(&stage) {
            return GuardrailOutcome::Allow(content.to_string());
        }
        let bytes = content.as_bytes();
        let has_email = memchr::memchr(b'@', bytes).is_some();
        let has_numeric = pii_has_numeric_candidate(bytes);
        if !has_email && !has_numeric {
            return GuardrailOutcome::Allow(content.to_string());
        }
        if has_email && !has_numeric {
            return GuardrailOutcome::Allow(
                self.patterns[0]
                    .replace_all(content, "[REDACTED]")
                    .into_owned(),
            );
        }
        GuardrailOutcome::Allow(redact_patterns_with_set(
            self.patterns,
            self.regex_set,
            content,
        ))
    }
}

/// Guardrail that redacts common secret/credential patterns in text.
///
/// Always allow-with-transform — never blocks.
pub struct SecretRedactGuardrail {
    pub(super) patterns: &'static [Regex],
    pub(super) fast_regex_set: Option<&'static RegexSet>,
    pub(super) stages: HashSet<GuardrailStage>,
}

impl SecretRedactGuardrail {
    pub fn new() -> Self {
        let mut stages = HashSet::new();
        stages.insert(GuardrailStage::Input);
        stages.insert(GuardrailStage::Output);
        SecretRedactGuardrail {
            patterns: SECRET_PATTERNS.as_slice(),
            fast_regex_set: SECRET_FAST_REGEX_SET.as_ref(),
            stages,
        }
    }

    pub fn for_stages(mut self, stages: impl IntoIterator<Item = GuardrailStage>) -> Self {
        self.stages = stages.into_iter().collect();
        self
    }
}

impl Default for SecretRedactGuardrail {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl GuardrailHandler for SecretRedactGuardrail {
    async fn check(&self, stage: GuardrailStage, content: &str) -> GuardrailOutcome {
        if !self.stages.contains(&stage) {
            return GuardrailOutcome::Allow(content.to_string());
        }
        if !secret_content_may_match(self.patterns, self.fast_regex_set, content) {
            return GuardrailOutcome::Allow(content.to_string());
        }
        GuardrailOutcome::Allow(redact_patterns_with_set(self.patterns, None, content))
    }
}

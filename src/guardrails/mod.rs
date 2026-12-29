//! Guardrail system — validate and optionally transform LLM inputs and outputs.
//!
//! Guardrails run at two points in the pipeline:
//!
//! - **Input** — on the user message, before any HTTP call to the LLM.
//!   A block propagates immediately as [`ChatError::Guardrail`].
//! - **Output** — on the final assistant text, after the tool loop.
//!   A block triggers an LLM retry loop (up to [`GuardrailRegistry::max_output_retries`])
//!   where the rejected response is appended with a "please revise" message; only after
//!   all retries are exhausted does the error propagate.
//!
//! # Quick-start
//!
//! ```rust,no_run
//! use superglue::guardrails::{
//!     BlocklistAction, BlocklistGuardrail, GuardrailConfig, GuardrailRegistry,
//! };
//! use std::sync::Arc;
//!
//! async fn example() -> Result<(), Box<dyn std::error::Error>> {
//!     let guardrails = GuardrailRegistry::new();
//!
//!     // Block any input containing "badword".
//!     guardrails
//!         .add_input(GuardrailConfig {
//!             name: "blocklist".into(),
//!             handler: Arc::new(
//!                 BlocklistGuardrail::new(&["badword"], BlocklistAction::Block)?,
//!             ),
//!         })
//!         .await;
//!     Ok(())
//! }
//! ```

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock};

use async_trait::async_trait;
use regex::{Regex, RegexSet};
use tokio::sync::RwLock;
use tracing::warn;

mod constants;
mod guardrail_redact;

pub use guardrail_redact::{
    LengthStrategy, MaxLengthGuardrail, PiiRedactGuardrail, SecretRedactGuardrail,
};

// ---------------------------------------------------------------------------
// Stage
// ---------------------------------------------------------------------------

/// Which side of the pipeline the guardrail applies to.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum GuardrailStage {
    Input,
    Output,
}

impl GuardrailStage {
    pub fn as_str(&self) -> &'static str {
        match self {
            GuardrailStage::Input => "input",
            GuardrailStage::Output => "output",
        }
    }
}

impl std::fmt::Display for GuardrailStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

// ---------------------------------------------------------------------------
// Outcome
// ---------------------------------------------------------------------------

/// Result of running a single guardrail handler.
#[derive(Debug)]
pub enum GuardrailOutcome {
    /// Content is allowed (possibly transformed — the inner `String` is the new content).
    Allow(String),
    /// Content is blocked. The inner `String` is the human-readable reason.
    Block(String),
}

// ---------------------------------------------------------------------------
// Error
// ---------------------------------------------------------------------------

/// Returned when content is blocked after all retries are exhausted.
#[derive(Debug)]
pub struct GuardrailError {
    pub stage: GuardrailStage,
    pub reason: String,
    pub guardrail_name: String,
}

impl GuardrailError {
    pub fn new(
        stage: GuardrailStage,
        guardrail_name: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        GuardrailError {
            stage,
            guardrail_name: guardrail_name.into(),
            reason: reason.into(),
        }
    }
}

impl std::fmt::Display for GuardrailError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "guardrail '{}' blocked {} content: {}",
            self.guardrail_name, self.stage, self.reason
        )
    }
}

impl std::error::Error for GuardrailError {}

// ---------------------------------------------------------------------------
// Handler trait
// ---------------------------------------------------------------------------

/// Async guardrail handler.
///
/// Implement this trait to validate or transform LLM inputs/outputs.
/// Return [`GuardrailOutcome::Allow`] with (possibly modified) content to pass
/// through, or [`GuardrailOutcome::Block`] to reject.
#[async_trait]
pub trait GuardrailHandler: Send + Sync {
    async fn check(&self, stage: GuardrailStage, content: &str) -> GuardrailOutcome;
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// Wraps a handler with a name for logging/error messages.
pub struct GuardrailConfig {
    pub name: String,
    pub handler: Arc<dyn GuardrailHandler>,
}

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

/// Stores input and output guardrails and runs them in registration order.
///
/// An empty registry (the default) adds no overhead.
///
/// `max_output_retries` controls how many times `complete_with_tools` will
/// re-invoke the LLM when the output is rejected (default 3).
pub struct GuardrailRegistry {
    input: RwLock<Vec<Arc<GuardrailConfig>>>,
    output: RwLock<Vec<Arc<GuardrailConfig>>>,
    has_input: AtomicBool,
    has_output: AtomicBool,
    pub max_output_retries: u32,
}

impl Default for GuardrailRegistry {
    fn default() -> Self {
        GuardrailRegistry {
            input: RwLock::new(Vec::new()),
            output: RwLock::new(Vec::new()),
            has_input: AtomicBool::new(false),
            has_output: AtomicBool::new(false),
            max_output_retries: 3,
        }
    }
}

impl GuardrailRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_max_output_retries(mut self, n: u32) -> Self {
        self.max_output_retries = n;
        self
    }

    /// Register a handler that applies to **input** (user messages).
    pub async fn add_input(&self, config: GuardrailConfig) {
        self.input.write().await.push(Arc::new(config));
        self.has_input.store(true, Ordering::Release);
    }

    /// Register a handler that applies to **output** (assistant responses).
    pub async fn add_output(&self, config: GuardrailConfig) {
        self.output.write().await.push(Arc::new(config));
        self.has_output.store(true, Ordering::Release);
    }

    /// Run all input handlers in registration order, chaining content transforms.
    /// Returns the first `Block` encountered, or `Allow` with the final content.
    pub async fn run_input(&self, content: &str) -> (GuardrailOutcome, String) {
        if !self.has_input.load(Ordering::Acquire) {
            return (GuardrailOutcome::Allow(content.to_string()), String::new());
        }
        let configs = {
            let guard = self.input.read().await;
            if guard.is_empty() {
                return (GuardrailOutcome::Allow(content.to_string()), String::new());
            }
            guard.clone()
        };
        self.run_chain(&configs, GuardrailStage::Input, content)
            .await
    }

    /// Run all output handlers in registration order, chaining content transforms.
    pub async fn run_output(&self, content: &str) -> (GuardrailOutcome, String) {
        if !self.has_output.load(Ordering::Acquire) {
            return (GuardrailOutcome::Allow(content.to_string()), String::new());
        }
        let configs = {
            let guard = self.output.read().await;
            if guard.is_empty() {
                return (GuardrailOutcome::Allow(content.to_string()), String::new());
            }
            guard.clone()
        };
        self.run_chain(&configs, GuardrailStage::Output, content)
            .await
    }

    /// Returns `true` when no input guardrails are registered.
    pub async fn input_is_empty(&self) -> bool {
        if !self.has_input.load(Ordering::Acquire) {
            return true;
        }
        self.input.read().await.is_empty()
    }

    /// Returns `true` when no output guardrails are registered.
    pub async fn output_is_empty(&self) -> bool {
        if !self.has_output.load(Ordering::Acquire) {
            return true;
        }
        self.output.read().await.is_empty()
    }

    async fn run_chain(
        &self,
        configs: &[Arc<GuardrailConfig>],
        stage: GuardrailStage,
        initial: &str,
    ) -> (GuardrailOutcome, String) {
        if configs.is_empty() {
            return (GuardrailOutcome::Allow(initial.to_string()), String::new());
        }
        let guard = crate::telemetry::openinference::GuardSpan::begin(stage.as_str(), initial);
        let mut current = initial.to_string();
        for cfg in configs {
            match cfg.handler.check(stage.clone(), &current).await {
                GuardrailOutcome::Allow(transformed) => {
                    current = transformed;
                }
                GuardrailOutcome::Block(reason) => {
                    guard.finish(&reason, true);
                    return (GuardrailOutcome::Block(reason), cfg.name.clone());
                }
            }
        }
        guard.finish(&current, false);
        (GuardrailOutcome::Allow(current), String::new())
    }
}

// ---------------------------------------------------------------------------
// Built-in: BlocklistGuardrail
// ---------------------------------------------------------------------------

/// Action taken when a blocklist pattern matches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlocklistAction {
    /// Reject the content entirely — returns `GuardrailOutcome::Block`.
    Block,
    /// Replace the matching text with `[REDACTED]` — returns `GuardrailOutcome::Allow`.
    Redact,
}

/// Guardrail that matches content against a list of regex patterns.
///
/// - `Block`: any match causes the content to be rejected.
/// - `Redact`: all matches are replaced with `[REDACTED]` and the content is allowed through.
pub struct BlocklistGuardrail {
    patterns: Vec<Regex>,
    regex_set: Option<RegexSet>,
    action: BlocklistAction,
    stages: HashSet<GuardrailStage>,
}

impl BlocklistGuardrail {
    /// Create a new blocklist guardrail.
    ///
    /// `patterns` is a list of regex strings. Returns an error if any pattern is invalid.
    /// `stages` controls which pipeline stages this guardrail applies to. Pass
    /// `[GuardrailStage::Input, GuardrailStage::Output]` to apply to both, or a single
    /// stage for one direction only.
    pub fn new(
        patterns: &[impl AsRef<str>],
        action: BlocklistAction,
    ) -> Result<Self, regex::Error> {
        let compiled = patterns
            .iter()
            .map(|p| Regex::new(p.as_ref()))
            .collect::<Result<Vec<_>, _>>()?;
        let regex_set = (compiled.len() > 1)
            .then(|| RegexSet::new(patterns.iter().map(AsRef::as_ref)))
            .transpose()?;
        let mut stages = HashSet::new();
        stages.insert(GuardrailStage::Input);
        stages.insert(GuardrailStage::Output);
        Ok(BlocklistGuardrail {
            patterns: compiled,
            regex_set,
            action,
            stages,
        })
    }

    /// Restrict this guardrail to only input or only output.
    pub fn for_stages(mut self, stages: impl IntoIterator<Item = GuardrailStage>) -> Self {
        self.stages = stages.into_iter().collect();
        self
    }
}

fn redact_patterns_with_set(patterns: &[Regex], set: Option<&RegexSet>, content: &str) -> String {
    if let Some(set) = set {
        let matches = set.matches(content);
        if !matches.matched_any() {
            return content.to_string();
        }
        let mut current = Cow::Borrowed(content);
        for idx in matches.iter() {
            if let Cow::Owned(updated) = patterns[idx].replace_all(&current, "[REDACTED]") {
                current = Cow::Owned(updated);
            }
        }
        return current.into_owned();
    }
    let mut current = Cow::Borrowed(content);
    for pat in patterns {
        if let Cow::Owned(updated) = pat.replace_all(&current, "[REDACTED]") {
            current = Cow::Owned(updated);
        }
    }
    current.into_owned()
}

#[cfg(test)]
mod secret_redact_tests;

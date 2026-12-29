use super::*;

/// Snapshot of the full LLM request payload immediately before an HTTP completion call.
#[derive(Debug, Clone)]
pub struct LlmPayloadSnapshot {
    pub round: u32,
    pub request_id: String,
    pub model: String,
    pub system_prompt: Option<String>,
    pub messages: Vec<ChatMessage>,
}

/// Opt-in observer for diagnostics / forensics (system prompt + messages per round).
#[derive(Clone)]
pub struct LlmPayloadObserver(pub(super) Arc<dyn Fn(LlmPayloadSnapshot) + Send + Sync>);

impl LlmPayloadObserver {
    pub fn new(observer: impl Fn(LlmPayloadSnapshot) + Send + Sync + 'static) -> Self {
        Self(Arc::new(observer))
    }

    pub fn notify(&self, snapshot: LlmPayloadSnapshot) {
        (self.0)(snapshot);
    }
}

impl fmt::Debug for LlmPayloadObserver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("LlmPayloadObserver(..)")
    }
}

/// Outcome of a completed turn (assistant returned text or empty after tool loop).
#[derive(Debug, Clone)]
pub struct CompletionOutcome {
    pub content: Option<String>,
    /// Number of completion HTTP calls performed.
    pub rounds: u32,
    /// Token usage reported by the final completion response.
    pub usage: Option<proto::Usage>,
    /// The `finish_reason` from the last choice.
    pub finish_reason: Option<String>,
    /// Correlation ID for this request (UUID v4 auto-generated if not supplied by caller).
    pub request_id: String,
    /// Full caller-visible chat history after this turn (user / assistant / tool roles).
    ///
    /// Excludes synthetic `system` rows injected from [`ChatOptions::system_prompt_blocks`]
    /// or [`ChatOptions::system_prompt`], and omits [`ChatOptions::volatile_suffix_blocks`],
    /// so this slice can be passed back into [`complete_with_tools`] on the next turn.
    pub messages: Vec<ChatMessage>,
    /// Model that produced the final successful HTTP response (after any fallback).
    pub model_used: String,
}

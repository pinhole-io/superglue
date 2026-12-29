use super::*;

/// A tool result asks the next round to answer without tools.
///
/// Only the tool messages at the end of the transcript are read.
pub(crate) fn tool_round_closes(messages: &[crate::openai::ChatMessage]) -> bool {
    messages
        .iter()
        .rev()
        .take_while(|message| message.role == "tool")
        .any(|message| {
            message
                .content
                .as_ref()
                .and_then(|content| content.as_text())
                .filter(|text| text.contains("close_tools"))
                .and_then(|text| serde_json::from_str::<Value>(text).ok())
                .and_then(|value| value.get("close_tools").and_then(Value::as_bool))
                .unwrap_or(false)
        })
}

/// Outcome of a streaming completion with tool rounds.
#[derive(Debug, Clone)]
pub struct StreamToolOutcome {
    pub content: String,
    pub finish_reason: Option<String>,
    pub usage: Option<proto::Usage>,
    pub request_id: String,
    pub rounds: u32,
    pub model_used: String,
    pub messages: Vec<ChatMessage>,
}

/// Messages supplied after a complete tool round and before the next model call.
pub type RoundBoundary = Arc<
    dyn Fn() -> Pin<Box<dyn Future<Output = Result<Vec<ChatMessage>, ChatError>> + Send>>
        + Send
        + Sync,
>;

pub(super) type StreamToolFut<'a> =
    Pin<Box<dyn Future<Output = Result<(String, ChatMessage), ChatError>> + Send + 'a>>;

/// Callbacks invoked for streamed assistant text and reasoning text.
pub struct StreamCallbacks<FO, FR> {
    /// Receives each assistant text delta.
    pub on_delta: FO,
    /// Receives each reasoning text delta.
    pub on_reasoning_delta: FR,
}

impl<FO, FR> StreamCallbacks<FO, FR> {
    /// Construct callbacks from the two delta handlers.
    #[must_use]
    pub fn new(on_delta: FO, on_reasoning_delta: FR) -> Self {
        Self {
            on_delta,
            on_reasoning_delta,
        }
    }
}

/// Stream handlers plus an optional round-boundary hook.
pub struct StreamToolHandlers<FO, FR> {
    /// Text and reasoning callbacks.
    pub callbacks: StreamCallbacks<FO, FR>,
    /// Optional messages injected at each safe round boundary.
    pub round_boundary: Option<RoundBoundary>,
}

impl<FO, FR> StreamToolHandlers<FO, FR> {
    /// Construct handlers with no round boundary.
    #[must_use]
    pub fn new(callbacks: StreamCallbacks<FO, FR>) -> Self {
        Self {
            callbacks,
            round_boundary: None,
        }
    }
}

impl<FO, FR> From<StreamCallbacks<FO, FR>> for StreamToolHandlers<FO, FR> {
    fn from(callbacks: StreamCallbacks<FO, FR>) -> Self {
        Self::new(callbacks)
    }
}

/// Stream a chat completion with multi-round tool execution (SSE).
///
/// Text deltas are forwarded to `callbacks.on_delta`. Reasoning text goes to
/// `callbacks.on_reasoning_delta`. Tool rounds mirror [`complete_with_tools`].
#[instrument(
    skip(http, registry, hooks, guardrails, caller_messages, options, callbacks),
    fields(model = %options.model)
)]
pub async fn stream_complete_with_tools<FO, FR>(
    http: &HttpClient,
    registry: &ToolRegistry,
    hooks: &HookRegistry,
    guardrails: &GuardrailRegistry,
    caller_messages: Vec<ChatMessage>,
    options: &ChatOptions,
    callbacks: StreamCallbacks<FO, FR>,
) -> Result<StreamToolOutcome, ChatError>
where
    FO: FnMut(String) + Send,
    FR: FnMut(String) + Send,
{
    stream_complete_with_tools_at_boundary(
        http,
        registry,
        hooks,
        guardrails,
        caller_messages,
        options,
        StreamToolHandlers::from(callbacks),
    )
    .await
}

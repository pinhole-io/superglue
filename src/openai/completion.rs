use super::*;

// ---------------------------------------------------------------------------
// Request
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,

    // Tools
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ChatTool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,

    // Sampling
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,

    // Limits
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_completion_tokens: Option<u32>,

    // Penalties
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,

    // Stop sequences
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<StopSequence>,

    // Output format
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormat>,

    // Logprobs
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<u32>,

    // Determinism / storage
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub store: Option<bool>,

    // Service
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,

    // Streaming
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,

    // Reasoning models (o1/o3/o4)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,

    /// Catch-all passthrough: any extra OpenAI parameter not explicitly typed above.
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

impl ChatCompletionRequest {
    /// Minimal constructor used by the chat loop.
    pub fn new(model: String, messages: Vec<ChatMessage>, tools: Option<Vec<ChatTool>>) -> Self {
        ChatCompletionRequest {
            model,
            messages,
            tools,
            tool_choice: None,
            parallel_tool_calls: None,
            temperature: None,
            top_p: None,
            n: None,
            max_completion_tokens: None,
            presence_penalty: None,
            frequency_penalty: None,
            stop: None,
            response_format: None,
            logprobs: None,
            top_logprobs: None,
            seed: None,
            store: None,
            service_tier: None,
            stream: None,
            stream_options: None,
            reasoning_effort: None,
            extra: HashMap::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// Response — logprobs
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TokenLogprob {
    pub token: String,
    #[serde(default)]
    pub bytes: Option<Vec<u8>>,
    pub logprob: f64,
    #[serde(default)]
    pub top_logprobs: Vec<TopLogprob>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TopLogprob {
    pub token: String,
    #[serde(default)]
    pub bytes: Option<Vec<u8>>,
    pub logprob: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChoiceLogprobs {
    #[serde(default)]
    pub content: Option<Vec<TokenLogprob>>,
    #[serde(default)]
    pub refusal: Option<Vec<TokenLogprob>>,
}

// ---------------------------------------------------------------------------
// Response — usage
// ---------------------------------------------------------------------------

/// Breakdown of completion token types.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TokenDetails {
    #[serde(default)]
    pub reasoning_tokens: u32,
    #[serde(default)]
    pub audio_tokens: u32,
    #[serde(default)]
    pub accepted_prediction_tokens: u32,
    #[serde(default)]
    pub rejected_prediction_tokens: u32,
    #[serde(default)]
    pub cached_tokens: u32,
}

/// Usage statistics returned in the response.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Usage {
    #[serde(default)]
    pub prompt_tokens: u32,
    #[serde(default)]
    pub completion_tokens: u32,
    #[serde(default)]
    pub total_tokens: u32,
    #[serde(default)]
    pub completion_tokens_details: Option<TokenDetails>,
    #[serde(default)]
    pub prompt_tokens_details: Option<TokenDetails>,
    /// DeepSeek native cache hits. Aggregators sometimes forward this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_hit_tokens: Option<u32>,
    /// Anthropic-style cache hits. Aggregators sometimes forward this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read_input_tokens: Option<u32>,
    /// Top-level cache hits used by some OpenAI-compatible forks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u32>,
    /// Billed USD when the provider sends `cost`, `cost_usd`, or `total_cost`.
    #[serde(default, alias = "cost_usd", alias = "total_cost")]
    pub cost: Option<f64>,
}

// ---------------------------------------------------------------------------
// Response — annotations (web search citations etc.)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct UrlCitation {
    pub start_index: u32,
    pub end_index: u32,
    pub title: String,
    pub url: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Annotation {
    #[serde(rename = "type")]
    pub kind: String,
    pub url_citation: UrlCitation,
}

// ---------------------------------------------------------------------------
// Response — main types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatCompletionResponse {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub object: Option<String>,
    /// Unix timestamp of when the completion was created.
    #[serde(default)]
    pub created: u64,
    pub choices: Vec<ChatChoice>,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub usage: Option<Usage>,
    #[serde(default)]
    pub service_tier: Option<String>,
    /// Deprecated; backend config fingerprint.
    #[serde(default)]
    pub system_fingerprint: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatChoice {
    #[serde(default)]
    pub index: u32,
    pub message: ChatMessage,
    #[serde(default)]
    pub finish_reason: Option<String>,
    #[serde(default)]
    pub logprobs: Option<ChoiceLogprobs>,
}

// ---------------------------------------------------------------------------
// Streaming response types (stream: true → Server-Sent Events)
// ---------------------------------------------------------------------------

/// One SSE payload from a `stream: true` chat completion response.
#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionChunk {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub object: String,
    #[serde(default)]
    pub created: u64,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub choices: Vec<ChunkChoice>,
    /// Only present when `stream_options.include_usage = true` and finish_reason = "stop".
    #[serde(default)]
    pub usage: Option<Usage>,
}

/// One choice inside a streaming chunk.
#[derive(Debug, Clone, Deserialize)]
pub struct ChunkChoice {
    #[serde(default)]
    pub index: u32,
    pub delta: DeltaMessage,
    #[serde(default)]
    pub finish_reason: Option<String>,
    #[serde(default)]
    pub logprobs: Option<ChoiceLogprobs>,
}

/// The delta carried by each chunk — fields are absent until the model first emits them.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct DeltaMessage {
    #[serde(default)]
    pub role: Option<String>,
    /// Text content delta for this chunk.
    #[serde(default)]
    pub content: Option<String>,
    /// OpenRouter / reasoning models: string or object with `text` / `content`.
    #[serde(default)]
    pub reasoning: Option<Value>,
    /// DeepSeek chat completions: `reasoning_content`.
    #[serde(default)]
    pub reasoning_content: Option<String>,
    /// OpenRouter structured reasoning parts (`reasoning.text`, summaries).
    #[serde(default)]
    pub reasoning_details: Option<Vec<Value>>,
    /// Tool call deltas — each entry maps to a tool call by index.
    #[serde(default)]
    pub tool_calls: Option<Vec<StreamToolCallDelta>>,
    #[serde(default)]
    pub refusal: Option<String>,
}

impl DeltaMessage {
    /// Provider thinking text for this chunk, if any.
    ///
    /// Prefers the string fields. Falls back to `reasoning_details` text/summary.
    /// Skips encrypted parts.
    #[must_use]
    pub fn reasoning_text(&self) -> Option<String> {
        if let Some(text) = nonempty_text(self.reasoning_content.as_deref()) {
            return Some(text.to_string());
        }
        if let Some(text) = self.reasoning.as_ref().and_then(text_from_reasoning_value) {
            return Some(text);
        }
        reasoning_details_text(self.reasoning_details.as_deref())
    }
}

pub(super) fn nonempty_text(s: Option<&str>) -> Option<&str> {
    s.filter(|text| !text.is_empty())
}

pub(crate) fn text_from_reasoning_value(value: &Value) -> Option<String> {
    match value {
        Value::String(text) if !text.is_empty() => Some(text.clone()),
        Value::Object(_) => ["text", "content", "summary"]
            .into_iter()
            .find_map(|key| nonempty_text(value.get(key).and_then(Value::as_str)))
            .map(str::to_string),
        _ => None,
    }
}

pub(super) fn reasoning_details_text(details: Option<&[Value]>) -> Option<String> {
    let details = details?;
    let mut out = String::new();
    for item in details {
        let kind = item.get("type").and_then(Value::as_str).unwrap_or("");
        if kind.contains("encrypted") {
            continue;
        }
        if let Some(text) = nonempty_text(item.get("text").and_then(Value::as_str)) {
            out.push_str(text);
            continue;
        }
        if let Some(text) = nonempty_text(item.get("summary").and_then(Value::as_str)) {
            out.push_str(text);
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

/// A partial tool call carried by a streaming chunk.
#[derive(Debug, Clone, Deserialize)]
pub struct StreamToolCallDelta {
    /// Index of the tool call being accumulated (stable across chunks for the same call).
    #[serde(default)]
    pub index: u32,
    /// Only present in the first chunk for a given tool call.
    #[serde(default)]
    pub id: Option<String>,
    /// Only present in the first chunk for a given tool call.
    #[serde(rename = "type")]
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub function: Option<StreamFunctionDelta>,
}

/// Partial function name / arguments for a streaming tool call.
#[derive(Debug, Clone, Deserialize)]
pub struct StreamFunctionDelta {
    /// Present only in the first chunk for this tool call.
    #[serde(default)]
    pub name: Option<String>,
    /// Argument JSON fragment — concatenate across chunks to get the full JSON.
    #[serde(default)]
    pub arguments: Option<String>,
}

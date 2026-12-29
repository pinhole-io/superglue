use super::*;

#[doc(hidden)]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ResponseInput {
    Text(String),
    Items(Vec<ResponseInputItem>),
}

#[doc(hidden)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponseTool {
    pub r#type: String,
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub parameters: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct ResponseObject {
    #[serde(default)]
    pub(super) id: String,
    #[serde(default)]
    pub(super) output: Vec<ResponseOutputItem>,
    pub(super) usage: Option<ResponseUsage>,
    #[serde(skip)]
    pub(super) provider_blocks: Option<Vec<Value>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct ResponseUsageDetails {
    #[serde(default)]
    pub(super) cached_tokens: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct ResponseUsage {
    pub(super) input_tokens: Option<u32>,
    pub(super) output_tokens: Option<u32>,
    pub(super) total_tokens: Option<u32>,
    #[serde(default)]
    pub(super) input_tokens_details: Option<ResponseUsageDetails>,
    #[serde(default, alias = "cost_usd", alias = "total_cost")]
    pub(super) cost: Option<f64>,
}

#[derive(Deserialize)]
pub(super) struct FastResponsesDelta<'a> {
    #[serde(default, borrow)]
    pub(super) r#type: Option<Cow<'a, str>>,
    #[serde(default, borrow)]
    pub(super) delta: Option<Cow<'a, str>>,
}

pub(super) struct ResponsesPostCall<'a> {
    pub(super) http: &'a HttpClient,
    pub(super) credentials: &'a crate::providers::ProviderCredentials,
    pub(super) messages: &'a [ChatMessage],
    pub(super) tool_specs: Option<&'a [ToolSpec]>,
    pub(super) body: crate::providers::ProviderResponsesBody<'a>,
    pub(super) options: &'a ChatOptions,
    pub(super) request_id: &'a str,
    pub(super) round: u32,
}

#[derive(Debug, Clone)]
pub(super) struct StreamedFunctionCall {
    pub(super) call_id: String,
    pub(super) name: String,
    pub(super) arguments: String,
}

#[derive(Debug, Default)]
pub(super) struct ResponsesStreamRound {
    pub(super) reasoning: String,
    pub(super) content: String,
    pub(super) function_calls: Vec<StreamedFunctionCall>,
    pub(super) response_id: String,
    pub(super) usage: Option<proto::Usage>,
    pub(super) raw_output: Vec<ResponseOutputItem>,
    pub(super) stream_error: Option<String>,
    pub(super) chat_tool_dispatch: stream_tools::StreamingToolDispatch,
    pub(super) chat_finish_reason: Option<String>,
    pub(super) provider_blocks: Option<Vec<Value>>,
    pub(super) reasoning_trace: crate::openai::ReasoningTrace,
    /// Set once a terminal SSE event arrives so the reader stops instead of
    /// waiting for the provider to close the connection.
    pub(super) terminal: bool,
}

pub(super) enum StreamedRound {
    Complete(Box<ResponsesStreamRound>, String),
    StallBeforeFirstToken,
}

#[cfg(test)]
pub(super) struct ApplyResponsesStreamEvent<'a, FO, FR> {
    pub(super) v: &'a Value,
    pub(super) event_type: &'a str,
    pub(super) round_state: &'a mut ResponsesStreamRound,
    pub(super) on_delta: &'a mut FO,
    pub(super) on_reasoning_delta: &'a mut FR,
    pub(super) status_emitter: Option<&'a Arc<StatusEmitter>>,
    pub(super) request_id: &'a str,
    pub(super) round: u32,
    pub(super) model: &'a str,
}

pub(super) struct ResponsesRouterRound<'a> {
    pub(super) http: &'a HttpClient,
    pub(super) credentials: &'a crate::providers::ProviderCredentials,
    pub(super) messages: &'a mut Vec<ChatMessage>,
    pub(super) active_set: &'a mut ActiveToolSet,
    pub(super) tool_calls: &'a [ToolCall],
    pub(super) provider_blocks: Option<Vec<Value>>,
    pub(super) assistant_text: Option<String>,
    pub(super) route_model: &'a str,
    pub(super) options: &'a ChatOptions,
    pub(super) request_id: &'a str,
    pub(super) round: u32,
    pub(super) previous_response_id: &'a mut Option<String>,
    pub(super) tool_input: &'a mut Option<Vec<ResponseInputItem>>,
}

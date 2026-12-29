use super::*;

pub(super) struct CountWriter(pub(super) usize);

impl std::io::Write for CountWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 += buf.len();
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Parsed gateway completion request with optional master-key user field.
#[derive(Debug, serde::Deserialize)]
pub struct GatewayCompletionBody {
    #[serde(flatten)]
    pub completion: ChatCompletionRequest,
    /// Required when using the master key; ignored for virtual keys.
    #[serde(default)]
    pub user: Option<String>,
}

/// Parsed gateway Responses request with optional master-key user field.
#[derive(Debug, serde::Deserialize)]
pub struct GatewayResponsesBody {
    pub model: String,
    pub input: Value,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(flatten)]
    pub extra: std::collections::HashMap<String, Value>,
    #[serde(default)]
    pub user: Option<String>,
}

#[derive(serde::Deserialize)]
pub(super) struct ChatUsageEnvelope {
    #[serde(default)]
    pub(super) id: Option<String>,
    #[serde(default)]
    pub(super) usage: Option<crate::openai::Usage>,
}

#[derive(serde::Deserialize)]
pub(super) struct ResponsesUsageEnvelope {
    #[serde(default)]
    pub(super) id: Option<String>,
    #[serde(default)]
    pub(super) usage: Option<Value>,
}

#[derive(Serialize)]
pub(super) struct PatchedChatCompletionRef<'a> {
    pub(super) model: &'a str,
    pub(super) messages: &'a [ChatMessage],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) tools: Option<&'a [ChatTool]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) tool_choice: Option<&'a ToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) parallel_tool_calls: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) n: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) max_completion_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) presence_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) frequency_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) stop: Option<&'a StopSequence>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) response_format: Option<&'a ResponseFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) logprobs: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) top_logprobs: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) store: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) service_tier: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) stream_options: Option<&'a StreamOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) reasoning_effort: Option<Cow<'a, str>>,
    #[serde(flatten)]
    pub(super) extra: &'a HashMap<String, Value>,
}

pub(super) struct ProxyForward<'a, B> {
    pub(super) state: &'a GatewayState,
    pub(super) auth: &'a AuthContext,
    pub(super) body: B,
    pub(super) target: ProxyTarget,
    pub(super) request_id: String,
    pub(super) user_id: String,
    pub(super) hold: BudgetGuard,
    #[cfg(feature = "capture")]
    pub(super) tap: CaptureTap,
}

pub(super) struct ProxySseSpawn<S> {
    pub(super) db: Database,
    pub(super) byte_stream: S,
    pub(super) key_id: Option<String>,
    pub(super) user_id: String,
    pub(super) model_raw: String,
    pub(super) request_id: String,
    pub(super) responses: bool,
    pub(super) hold: BudgetGuard,
    #[cfg(feature = "capture")]
    pub(super) tap: CaptureTap,
}

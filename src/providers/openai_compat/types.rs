use super::*;

impl OpenAiCompatProvider {
    #[must_use]
    pub fn new(provider: ProviderId) -> Self {
        Self { provider }
    }
}

#[derive(Deserialize)]
pub(super) struct OpenAiChatResponseEnvelope {
    pub(super) choices: Vec<OpenAiChatChoiceEnvelope>,
    #[serde(default)]
    pub(super) usage: Option<crate::openai::Usage>,
}

#[derive(Deserialize)]
pub(super) struct OpenAiChatChoiceEnvelope {
    pub(super) message: OpenAiChatMessageEnvelope,
    #[serde(default)]
    pub(super) finish_reason: Option<String>,
}

#[derive(Deserialize)]
pub(super) struct OpenAiChatMessageEnvelope {
    #[serde(default)]
    pub(super) content: Option<MessageContent>,
    #[serde(default)]
    pub(super) tool_calls: Option<Vec<ToolCall>>,
    #[serde(default)]
    pub(super) reasoning_content: Option<String>,
    #[serde(default)]
    pub(super) reasoning: Option<Value>,
    #[serde(default)]
    pub(super) reasoning_details: Option<Vec<Value>>,
}

#[derive(Serialize)]
#[serde(untagged)]
pub(super) enum ToolsField<'a> {
    Raw(&'a serde_json::value::RawValue),
    Slice(&'a [ChatTool]),
}

#[derive(Serialize)]
pub(super) struct ChatCompletionRequestRef<'a> {
    pub(super) model: &'a str,
    pub(super) messages: &'a [OpenAiWireMessage<'a>],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) tools: Option<ToolsField<'a>>,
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
    pub(super) reasoning_effort: Option<&'a str>,
    #[serde(flatten)]
    pub(super) extra: &'a HashMap<String, Value>,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub(super) extra_json: Option<&'a serde_json::Map<String, Value>>,
}

pub(super) struct FilteredExtraMap<'a> {
    pub(super) map: &'a serde_json::Map<String, Value>,
    pub(super) strip_prev_id_and_store: bool,
    pub(super) strip_prompt_cache_key: bool,
}

impl Serialize for FilteredExtraMap<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut ser = serializer.serialize_map(None)?;
        for (k, v) in self.map {
            if self.strip_prev_id_and_store && (k == "previous_response_id" || k == "store") {
                continue;
            }
            if self.strip_prompt_cache_key && k == "prompt_cache_key" {
                continue;
            }
            ser.serialize_entry(k, v)?;
        }
        ser.end()
    }
}

#[derive(Serialize)]
pub(super) struct ResponseCreateRequestBytesRef<'a> {
    pub(super) model: &'a str,
    pub(super) input: &'a crate::responses::ResponseInput,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) instructions: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) tools: Option<&'a [crate::responses::ResponseTool]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) previous_response_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) tool_choice: Option<&'a ToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) reasoning: Option<&'a crate::responses::ResponseReasoning>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) prompt_cache_key: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) cache_control: Option<CacheControlRef>,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub(super) extra_json: Option<FilteredExtraMap<'a>>,
}

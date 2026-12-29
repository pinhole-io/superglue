use super::opt::deserialize_opt_borrowed_cow;
use super::*;

pub(super) type EarlyStreamToolFut<'a> = Pin<
    Box<dyn std::future::Future<Output = Result<(String, ChatMessage), ChatError>> + Send + 'a>,
>;

#[derive(Deserialize)]
pub(crate) struct FastChatChunk<'a> {
    #[serde(borrow, default)]
    pub(super) choices: FastChoices<'a>,
    #[serde(borrow, default)]
    pub(super) usage: Option<&'a RawValue>,
}

#[derive(Deserialize)]
pub(crate) struct FastChunkChoice<'a> {
    #[serde(borrow, default)]
    pub(crate) delta: FastDelta<'a>,
    #[serde(borrow, default, deserialize_with = "deserialize_opt_borrowed_cow")]
    pub(crate) finish_reason: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    pub(crate) logprobs: Option<&'a RawValue>,
}

#[derive(Default, Deserialize)]
pub(crate) struct FastDelta<'a> {
    #[serde(borrow, default, deserialize_with = "deserialize_opt_borrowed_cow")]
    pub(crate) content: Option<Cow<'a, str>>,
    #[serde(borrow, default, deserialize_with = "deserialize_opt_borrowed_cow")]
    pub(crate) reasoning_content: Option<Cow<'a, str>>,
    #[serde(borrow, default, deserialize_with = "deserialize_opt_borrowed_cow")]
    pub(crate) reasoning: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    pub(crate) tool_calls: Option<&'a RawValue>,
    #[serde(borrow, default)]
    pub(crate) reasoning_details: Option<&'a RawValue>,
}

impl FastDelta<'_> {
    pub(crate) fn reasoning_text(&self) -> Option<&str> {
        self.reasoning_content
            .as_deref()
            .filter(|s| !s.is_empty())
            .or_else(|| self.reasoning.as_deref().filter(|s| !s.is_empty()))
    }
}

pub(crate) enum FastChatChunkResult<'a> {
    Empty,
    One(FastChunkChoice<'a>),
}

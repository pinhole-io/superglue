use super::*;

impl<'de, 'a> Deserialize<'de> for FastChoices<'a>
where
    'de: 'a,
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor<'a>(std::marker::PhantomData<&'a ()>);
        impl<'de, 'a> serde::de::Visitor<'de> for Visitor<'a>
        where
            'de: 'a,
        {
            type Value = FastChoices<'a>;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a choices array or null")
            }

            fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
                Ok(FastChoices::Empty)
            }

            fn visit_none<E: serde::de::Error>(self) -> Result<Self::Value, E> {
                Ok(FastChoices::Empty)
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let Some(first) = seq.next_element::<FastChunkChoice<'a>>()? else {
                    return Ok(FastChoices::Empty);
                };
                if seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                    while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                    return Ok(FastChoices::Multiple);
                }
                Ok(FastChoices::One(first))
            }
        }
        deserializer.deserialize_any(Visitor(std::marker::PhantomData))
    }
}

pub(crate) fn try_parse_fast_chat_chunk(data: &str) -> Option<FastChatChunkResult<'_>> {
    let chunk: FastChatChunk<'_> = serde_json::from_str(data).ok()?;
    if chunk.usage.is_some() {
        return None;
    }
    match chunk.choices {
        FastChoices::Empty => Some(FastChatChunkResult::Empty),
        FastChoices::One(choice) => {
            if choice.logprobs.is_some()
                || choice.delta.tool_calls.is_some()
                || choice.delta.reasoning_details.is_some()
            {
                return None;
            }
            Some(FastChatChunkResult::One(choice))
        }
        FastChoices::Multiple => None,
    }
}

/// Parse plain text delta content from an OpenAI-compatible SSE payload without heap allocations.
#[doc(hidden)]
#[must_use]
pub fn parse_fast_chat_delta(data: &str) -> Option<Cow<'_, str>> {
    match try_parse_fast_chat_chunk(data)? {
        FastChatChunkResult::One(choice) => choice.delta.content.filter(|s| !s.is_empty()),
        FastChatChunkResult::Empty => None,
    }
}

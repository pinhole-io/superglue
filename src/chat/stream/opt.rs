use super::*;

pub(crate) fn heartbeat_stall() -> ChatError {
    tracing::warn!("LLM stream heartbeats carried no model tokens");
    ChatError::Http(HttpError::StreamTimeout {
        phase: crate::http::StreamTimeoutPhase::Idle,
    })
}

pub(crate) async fn emit_reasoning_delta(
    emitter: Option<&Arc<StatusEmitter>>,
    request_id: &str,
    model: &str,
    round: u32,
    delta: &str,
) {
    let Some(emitter) = emitter else {
        return;
    };
    if delta.is_empty() {
        return;
    }
    let mut ev = ProcessEvent::new(ProcessEventKind::ReasoningDelta, request_id, model);
    ev.round = round;
    ev.metadata.insert("delta".to_string(), delta.to_string());
    emit_safe(Some(emitter), ev).await;
}

pub(super) fn deserialize_opt_borrowed_cow<'de: 'a, 'a, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Cow<'a, str>>, D::Error> {
    struct StrVisitor;
    impl<'de> serde::de::Visitor<'de> for StrVisitor {
        type Value = Cow<'de, str>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a string")
        }

        fn visit_borrowed_str<E: serde::de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
            Ok(Cow::Borrowed(v))
        }

        fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
            Ok(Cow::Owned(v.to_owned()))
        }

        fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
            Ok(Cow::Owned(v))
        }
    }

    struct OptVisitor;
    impl<'de> serde::de::Visitor<'de> for OptVisitor {
        type Value = Option<Cow<'de, str>>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("an optional string")
        }

        fn visit_none<E: serde::de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_some<D2: serde::Deserializer<'de>>(
            self,
            deserializer: D2,
        ) -> Result<Self::Value, D2::Error> {
            deserializer.deserialize_str(StrVisitor).map(Some)
        }
    }

    deserializer.deserialize_option(OptVisitor)
}

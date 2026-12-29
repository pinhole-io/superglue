use super::*;

#[cfg(any(test, feature = "otlp"))]
pub(super) fn push_parts(
    attrs: &mut Vec<Attr>,
    base: &str,
    parts: &[ContentPart],
    mode: ScrubMode,
) {
    for (index, part) in parts.iter().enumerate() {
        let part_base = format!("{base}.contents.{index}.message_content");
        match part {
            ContentPart::Text { text } => {
                attrs.push(str_attr(format!("{part_base}.type"), "text"));
                attrs.push(str_attr(format!("{part_base}.text"), sensitive(text, mode)));
            }
            ContentPart::ImageUrl { image_url } => {
                attrs.push(str_attr(format!("{part_base}.type"), "image"));
                attrs.push(str_attr(
                    format!("{part_base}.image.image.url"),
                    scrub_image_url(&image_url.url, mode),
                ));
            }
            ContentPart::ImageRef { hash, .. } => {
                attrs.push(str_attr(format!("{part_base}.type"), "image"));
                attrs.push(str_attr(
                    format!("{part_base}.image.image.url"),
                    sensitive(&format!("image-ref:{hash}"), mode),
                ));
            }
            ContentPart::InputAudio { .. } => {
                attrs.push(str_attr(format!("{part_base}.type"), "audio"));
                attrs.push(str_attr(format!("{part_base}.audio.audio.url"), "[audio]"));
            }
            ContentPart::File { file } => {
                attrs.push(str_attr(format!("{part_base}.type"), "text"));
                let label = file
                    .filename
                    .as_deref()
                    .or(file.file_id.as_deref())
                    .unwrap_or("file");
                attrs.push(str_attr(
                    format!("{part_base}.text"),
                    sensitive(label, mode),
                ));
            }
        }
    }
}

#[cfg(any(test, feature = "otlp"))]
pub(super) fn push_tools(attrs: &mut Vec<Attr>, tools: &[ToolSpec]) {
    for (index, spec) in tools.iter().enumerate() {
        let base = format!("llm.tools.{index}.tool");
        attrs.push(str_attr(format!("{base}.name"), spec.name.clone()));
        if let Some(description) = &spec.description {
            attrs.push(str_attr(format!("{base}.description"), description.clone()));
        }
        let mut function = serde_json::Map::new();
        function.insert("name".into(), serde_json::json!(spec.name));
        if let Some(description) = &spec.description {
            function.insert("description".into(), serde_json::json!(description));
        }
        function.insert("parameters".into(), spec.parameters_schema.clone());
        let schema = serde_json::json!({
            "type": "function",
            "function": function,
        });
        attrs.push(str_attr(
            format!("{base}.json_schema"),
            truncate(&schema.to_string()),
        ));
    }
}

#[cfg(any(test, feature = "otlp"))]
pub(crate) fn llm_request_attributes(start: &LlmStart<'_>, mode: ScrubMode) -> Vec<Attr> {
    let mut attrs = Vec::new();
    attrs.push(str_attr(SPAN_KIND, SpanKind::Llm.as_str()));
    push_session(&mut attrs, start.session_id);
    if !start.model_name.is_empty() {
        attrs.push(str_attr("llm.model_name", start.model_name));
        attrs.push(str_attr("llm.request.model_name", start.model_name));
    }
    if !start.provider.is_empty() {
        attrs.push(str_attr("llm.provider", start.provider));
        attrs.push(str_attr("llm.system", start.provider));
    }
    attrs.push(str_attr(
        "llm.invocation_parameters",
        invocation_json(start.params),
    ));
    for (index, message) in start.messages.iter().enumerate() {
        push_message(&mut attrs, "llm.input_messages", index, message, mode);
    }
    if let Some(tools) = start.tools {
        push_tools(&mut attrs, tools);
    }
    attrs
}

#[cfg(any(test, feature = "otlp"))]
pub(crate) fn llm_response_attributes(done: &LlmFinish<'_>, mode: ScrubMode) -> Vec<Attr> {
    let mut attrs = Vec::new();
    if !done.model_name.is_empty() {
        attrs.push(str_attr("llm.model_name", done.model_name));
        attrs.push(str_attr("llm.response.model_name", done.model_name));
    }
    if !done.provider.is_empty() {
        attrs.push(str_attr("llm.provider", done.provider));
        attrs.push(str_attr("llm.system", done.provider));
    }
    if let Some(reason) = done.finish_reason {
        attrs.push(str_attr("llm.finish_reason", reason));
    }
    if let Some(usage) = done.usage {
        push_usage(&mut attrs, usage);
    }
    push_message(&mut attrs, "llm.output_messages", 0, done.output, mode);
    attrs
}

pub(crate) fn chain_attributes(session_id: &str) -> Vec<Attr> {
    let mut attrs = vec![str_attr(SPAN_KIND, SpanKind::Chain.as_str())];
    push_session(&mut attrs, session_id);
    attrs
}

pub(crate) fn agent_attributes(agent_id: &str, session_id: &str) -> Vec<Attr> {
    let mut attrs = vec![str_attr(SPAN_KIND, SpanKind::Agent.as_str())];
    push_session(&mut attrs, session_id);
    if !agent_id.is_empty() {
        attrs.push(str_attr("agent.name", agent_id));
        attrs.push(str_attr("agent.id", agent_id));
    }
    attrs
}

pub(crate) fn tool_attributes(session_id: &str, name: &str, tool_id: &str) -> Vec<Attr> {
    let mut attrs = vec![str_attr(SPAN_KIND, SpanKind::Tool.as_str())];
    push_session(&mut attrs, session_id);
    attrs.push(str_attr("tool.name", name));
    if !tool_id.is_empty() {
        attrs.push(str_attr("tool.id", tool_id));
    }
    attrs
}

pub(crate) fn io_attributes(
    input: Option<&str>,
    output: Option<&str>,
    mime: &str,
    mode: ScrubMode,
) -> Vec<Attr> {
    let mut attrs = Vec::new();
    if let Some(value) = input {
        attrs.push(str_attr("input.mime_type", mime));
        attrs.push(str_attr("input.value", sensitive(value, mode)));
    }
    if let Some(value) = output {
        attrs.push(str_attr("output.mime_type", mime));
        attrs.push(str_attr("output.value", sensitive(value, mode)));
    }
    attrs
}

pub(crate) fn guardrail_attributes(stage: &str) -> Vec<Attr> {
    vec![
        str_attr(SPAN_KIND, SpanKind::Guardrail.as_str()),
        str_attr("metadata", format!(r#"{{"stage":"{stage}"}}"#)),
    ]
}

pub(crate) fn usage_attributes(usage: &proto::Usage) -> Vec<Attr> {
    let mut attrs = Vec::new();
    push_usage(&mut attrs, usage);
    attrs
}

#[cfg(feature = "otlp")]
pub(super) struct ActiveSpan {
    pub(super) span: tracing::Span,
    pub(super) finished: AtomicBool,
}

impl LlmSpan {
    pub(crate) fn begin_chat(start: &LlmStart<'_>) -> Self {
        #[cfg(feature = "otlp")]
        {
            if !is_otlp_active() {
                return Self { inner: None };
            }
            let span = tracing::info_span!("ChatCompletion");
            apply(&span, &llm_request_attributes(start, payload_mode()));
            Self {
                inner: Some(ActiveSpan {
                    span,
                    finished: AtomicBool::new(false),
                }),
            }
        }
        #[cfg(not(feature = "otlp"))]
        {
            let _ = (
                start.session_id,
                start.model_name,
                start.provider,
                start.messages.len(),
                start.tools.map(|tools| tools.len()),
                start.params.temperature,
                start.params.top_p,
                start.params.max_completion_tokens,
                start.params.reasoning_effort,
                start.params.seed,
            );
            Self {}
        }
    }

    pub(crate) fn fail(&self, message: &str) {
        #[cfg(feature = "otlp")]
        if let Some(inner) = &self.inner {
            mark_error(&inner.span, message);
            inner.finished.store(true, Ordering::Relaxed);
        }
        #[cfg(not(feature = "otlp"))]
        {
            let _ = (self, message);
        }
    }

    #[cfg(feature = "otlp")]
    pub(crate) fn finish(&self, done: &LlmFinish<'_>) {
        if let Some(inner) = &self.inner {
            apply(&inner.span, &llm_response_attributes(done, payload_mode()));
            inner.finished.store(true, Ordering::Relaxed);
        }
    }
}

impl Drop for LlmSpan {
    fn drop(&mut self) {
        #[cfg(feature = "otlp")]
        if let Some(inner) = &self.inner
            && !inner.finished.load(Ordering::Relaxed)
        {
            mark_error(&inner.span, "llm call ended without a recorded response");
        }
    }
}

/// `GUARDRAIL` span held for the duration of one guardrail chain.
pub(crate) struct GuardSpan {
    #[cfg(feature = "otlp")]
    pub(super) span: Option<tracing::Span>,
}

impl GuardSpan {
    pub(crate) fn begin(stage: &str, input: &str) -> Self {
        #[cfg(feature = "otlp")]
        {
            if !is_otlp_active() {
                return Self { span: None };
            }
            let span = tracing::info_span!("guardrail");
            let mut attrs = guardrail_attributes(stage);
            attrs.extend(io_attributes(Some(input), None, MIME_TEXT, payload_mode()));
            apply(&span, &attrs);
            Self { span: Some(span) }
        }
        #[cfg(not(feature = "otlp"))]
        {
            let _ = (guardrail_attributes(stage), input);
            Self {}
        }
    }

    pub(crate) fn finish(&self, output: &str, blocked: bool) {
        #[cfg(feature = "otlp")]
        if let Some(span) = &self.span {
            apply(
                span,
                &io_attributes(None, Some(output), MIME_TEXT, payload_mode()),
            );
            if blocked {
                mark_error(span, "guardrail blocked content");
            }
        }
        #[cfg(not(feature = "otlp"))]
        {
            let _ = (self, output, blocked);
        }
    }
}

pub(crate) fn tag_chain(session_id: &str) {
    if !is_otlp_active() {
        return;
    }
    apply_current(&chain_attributes(session_id));
}

pub(crate) fn tag_agent(agent_id: &str, session_id: &str) {
    if !is_otlp_active() {
        return;
    }
    apply_current(&agent_attributes(agent_id, session_id));
}

pub(crate) fn tag_llm(session_id: &str, model_name: &str, provider: &str) {
    if !is_otlp_active() {
        return;
    }
    let mut attrs = vec![str_attr(SPAN_KIND, SpanKind::Llm.as_str())];
    push_session(&mut attrs, session_id);
    if !model_name.is_empty() {
        attrs.push(str_attr("llm.model_name", model_name));
    }
    if !provider.is_empty() {
        attrs.push(str_attr("llm.provider", provider));
        attrs.push(str_attr("llm.system", provider));
    }
    apply_current(&attrs);
}

pub(crate) fn tag_tool(session_id: &str, name: &str, tool_id: &str) {
    if !is_otlp_active() {
        return;
    }
    apply_current(&tool_attributes(session_id, name, tool_id));
}

pub(crate) fn set_input_text(value: &str) {
    if !is_otlp_active() {
        return;
    }
    apply_current(&io_attributes(Some(value), None, MIME_TEXT, payload_mode()));
}

pub(crate) fn set_output_text(value: &str) {
    if !is_otlp_active() {
        return;
    }
    apply_current(&io_attributes(None, Some(value), MIME_TEXT, payload_mode()));
}

pub(crate) fn set_usage(usage: &proto::Usage) {
    if !is_otlp_active() {
        return;
    }
    apply_current(&usage_attributes(usage));
}

pub(crate) fn fail_current(message: &str) {
    #[cfg(feature = "otlp")]
    if is_otlp_active() {
        mark_error(&tracing::Span::current(), message);
    }
    #[cfg(not(feature = "otlp"))]
    {
        let _ = message;
    }
}

pub(super) fn apply_current(attrs: &[Attr]) {
    #[cfg(feature = "otlp")]
    apply(&tracing::Span::current(), attrs);
    #[cfg(not(feature = "otlp"))]
    {
        let _ = attrs;
    }
}

#[cfg(feature = "otlp")]
pub(super) fn apply(span: &tracing::Span, attrs: &[Attr]) {
    use opentelemetry::Value;
    use tracing_opentelemetry::OpenTelemetrySpanExt;
    for attr in attrs {
        match &attr.value {
            AttrValue::Str(value) => {
                span.set_attribute(attr.key.clone(), Value::from(value.clone()));
            }
            AttrValue::Int(value) => span.set_attribute(attr.key.clone(), *value),
            AttrValue::Float(value) => span.set_attribute(attr.key.clone(), *value),
        }
    }
}

#[cfg(feature = "otlp")]
pub(super) fn mark_error(span: &tracing::Span, message: &str) {
    use opentelemetry::trace::Status;
    use tracing_opentelemetry::OpenTelemetrySpanExt;
    span.set_status(Status::error(truncate(message)));
}

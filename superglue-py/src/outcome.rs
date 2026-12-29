use super::*;

pub(crate) fn completion_outcome_to_py(
    py: Python<'_>,
    outcome: CompletionOutcome,
) -> PyResult<PyCompletionOutcome> {
    let usage_py = outcome.usage.map(|u| {
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("prompt_tokens", u.prompt_tokens).ok();
        dict.set_item("completion_tokens", u.completion_tokens).ok();
        dict.set_item("total_tokens", u.total_tokens).ok();
        dict.unbind().into_any()
    });
    let messages_py = chat_messages_to_py_any(py, &outcome.messages)?;
    Ok(PyCompletionOutcome {
        content: outcome.content,
        rounds: outcome.rounds,
        usage: usage_py,
        request_id: outcome.request_id,
        model_used: outcome.model_used,
        messages: messages_py,
    })
}

pub(crate) fn effective_http(
    base: &Arc<HttpClient>,
    timeout_secs: Option<u64>,
    connect_timeout_secs: Option<u64>,
) -> PyResult<Arc<HttpClient>> {
    if timeout_secs.is_none() && connect_timeout_secs.is_none() {
        return Ok(Arc::clone(base));
    }
    let t = timeout_secs
        .map(Duration::from_secs)
        .unwrap_or(base.config.timeout);
    let ct = connect_timeout_secs
        .map(Duration::from_secs)
        .unwrap_or(base.config.connect_timeout);
    base.clone_with_timeouts(t, ct)
        .map(Arc::new)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

pub(crate) fn usage_to_py(py: Python<'_>, u: &superglue::proto::Usage) -> Py<PyAny> {
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("prompt_tokens", u.prompt_tokens).ok();
    dict.set_item("completion_tokens", u.completion_tokens).ok();
    dict.set_item("total_tokens", u.total_tokens).ok();
    dict.set_item("cost_usd", u.cost_usd).ok();
    dict.unbind().into_any()
}

pub(crate) fn response_outcome_to_py(py: Python<'_>, o: ResponseOutcome) -> PyResponseOutcome {
    let usage_py = o.usage.as_ref().map(|u| usage_to_py(py, u));
    PyResponseOutcome {
        id: o.id,
        content: o.content,
        rounds: o.rounds,
        usage: usage_py,
        request_id: o.request_id,
        model_used: o.model_used,
    }
}

pub(crate) fn response_stream_outcome_to_py(
    py: Python<'_>,
    o: ResponseStreamOutcome,
) -> PyResponseStreamOutcome {
    let usage_py = o.usage.as_ref().map(|u| usage_to_py(py, u));
    PyResponseStreamOutcome {
        id: o.id,
        content: o.content,
        usage: usage_py,
        request_id: o.request_id,
        model_used: o.model_used,
    }
}

pub(crate) fn stream_outcome_to_py(py: Python<'_>, o: StreamOutcome) -> PyStreamOutcome {
    let usage_py = o.usage.map(|u| {
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("prompt_tokens", u.prompt_tokens).ok();
        dict.set_item("completion_tokens", u.completion_tokens).ok();
        dict.set_item("total_tokens", u.total_tokens).ok();
        dict.unbind().into_any()
    });
    PyStreamOutcome {
        content: o.content,
        finish_reason: o.finish_reason,
        usage: usage_py,
        request_id: o.request_id,
    }
}

// ---------------------------------------------------------------------------
// StatusEmitter + ProcessEvent (Python bindings)
// ---------------------------------------------------------------------------

pub(crate) fn process_event_kind_str(kind: ProcessEventKind) -> &'static str {
    kind.as_str()
}

pub(crate) fn process_event_to_py(py: Python<'_>, event: &ProcessEvent) -> PyResult<Py<PyAny>> {
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("kind", process_event_kind_str(event.kind))?;
    dict.set_item("request_id", &event.request_id)?;
    dict.set_item("round", event.round)?;
    dict.set_item("model", &event.model)?;
    dict.set_item("tool_call_count", event.tool_call_count)?;
    if let Some(usage) = &event.usage {
        let u = pyo3::types::PyDict::new(py);
        u.set_item("prompt_tokens", usage.prompt_tokens)?;
        u.set_item("completion_tokens", usage.completion_tokens)?;
        u.set_item("total_tokens", usage.total_tokens)?;
        dict.set_item("usage", u)?;
    } else {
        dict.set_item("usage", py.None())?;
    }
    dict.set_item("estimated_cost_usd", event.estimated_cost_usd)?;
    dict.set_item("error_type", &event.error_type)?;
    dict.set_item("timestamp_ms", event.timestamp_ms)?;
    let meta = pyo3::types::PyDict::new(py);
    for (k, v) in &event.metadata {
        meta.set_item(k, v)?;
    }
    dict.set_item("metadata", meta)?;
    Ok(dict.into())
}

pub(crate) fn py_str_dict(dict: &Bound<'_, PyDict>) -> PyResult<HashMap<String, String>> {
    let mut out = HashMap::new();
    for (k, v) in dict.iter() {
        out.insert(k.extract()?, v.extract()?);
    }
    Ok(out)
}

use super::*;

pub(crate) const CLIENT_KWARGS: &[&str] = &[
    "model",
    "base_url",
    "system_prompt",
    "max_tool_rounds",
    "max_retries",
    "retry_initial_delay_ms",
    "retry_max_delay_ms",
    "retry_multiplier",
    "requests_per_second",
    "timeout_secs",
    "connect_timeout_secs",
    "max_output_retries",
    "pool_max_idle_per_host",
    "pool_idle_timeout_secs",
    "reasoning_effort",
    "status_emitter",
    "model_fallback_models",
    "api_keys",
    "requests_per_second_for",
    "max_upload_bytes",
    "tool_mode",
    "tool_route_model",
    "condense_tool_messages",
    "aaak_tool_condensing",
    "summarize_context_enabled",
    "summarize_context_threshold",
    "summarize_context_keep_recent",
    "aaak_compression_enabled",
    "aaak_compression_model",
];

pub(crate) const AGENT_SPEC_KWARGS: &[&str] = &[
    "goals",
    "constraints",
    "model",
    "max_tool_rounds",
    "max_output_retries",
    "system_prompt",
    "reasoning_effort",
];

pub(crate) const AGENT_ENGINE_KWARGS: &[&str] = &[
    "base_url",
    "model",
    "max_retries",
    "retry_initial_delay_ms",
    "retry_max_delay_ms",
    "retry_multiplier",
    "requests_per_second",
    "timeout_secs",
    "connect_timeout_secs",
    "pool_max_idle_per_host",
    "pool_idle_timeout_secs",
    "reasoning_effort",
    "status_emitter",
];

pub(crate) fn reject_unknown_kwargs(
    options: Option<&Bound<'_, PyDict>>,
    allowed: &[&str],
) -> PyResult<()> {
    let Some(options) = options else {
        return Ok(());
    };
    for key in options.keys() {
        let key: String = key.extract()?;
        if !allowed.iter().any(|allowed_key| *allowed_key == key) {
            return Err(PyValueError::new_err(format!(
                "unexpected keyword argument {key:?}"
            )));
        }
    }
    Ok(())
}

pub(crate) fn kwargs_get<'py, T>(
    options: Option<&Bound<'py, PyDict>>,
    key: &str,
) -> PyResult<Option<T>>
where
    T: for<'a> FromPyObject<'a, 'py>,
{
    let Some(options) = options else {
        return Ok(None);
    };
    match options.get_item(key)? {
        Some(value) if !value.is_none() => match value.extract::<T>() {
            Ok(parsed) => Ok(Some(parsed)),
            Err(_) => Err(PyValueError::new_err(format!(
                "invalid value for keyword argument {key:?}"
            ))),
        },
        _ => Ok(None),
    }
}

pub(crate) fn kwargs_or<'py, T>(
    options: Option<&Bound<'py, PyDict>>,
    key: &str,
    default: T,
) -> PyResult<T>
where
    T: for<'a> FromPyObject<'a, 'py>,
{
    Ok(kwargs_get(options, key)?.unwrap_or(default))
}

pub(crate) fn provider_credentials_from_api_keys(
    api_keys: &HashMap<String, String>,
) -> superglue::providers::ProviderCredentials {
    let mut creds = superglue::providers::ProviderCredentials::from_env();
    for (name, key) in api_keys {
        if let Some(pid) = provider_id_from_str(name) {
            creds.insert_key(pid, key);
        }
    }
    creds
}

pub(crate) fn provider_qps_from_map(
    map: &HashMap<String, u32>,
) -> HashMap<superglue::providers::ProviderId, u32> {
    let mut out = HashMap::new();
    for (name, qps) in map {
        if let Some(pid) = provider_id_from_str(name) {
            out.insert(pid, *qps);
        }
    }
    out
}

pub(crate) fn file_purpose_from_str(s: &str) -> PyResult<FilePurpose> {
    match s {
        "assistants" => Ok(FilePurpose::Assistants),
        "user_data" => Ok(FilePurpose::UserData),
        "batch" => Ok(FilePurpose::Batch),
        other => Err(PyValueError::new_err(format!(
            "unknown file purpose: {other}"
        ))),
    }
}

pub(crate) fn finalize_call_options(
    base: &ChatOptions,
    status_emitter: &Option<Arc<StatusEmitter>>,
    request_id: Option<String>,
    reasoning_effort: Option<String>,
) -> ChatOptions {
    let mut options = base.clone();
    options.request_id = request_id;
    options.status_emitter = status_emitter.clone();
    if let Some(re) = reasoning_effort {
        options.reasoning_effort = Some(re);
    }
    options
}

pub(crate) fn graph_client(client: &PyClient) -> superglue::Client {
    superglue::Client::from_parts(
        client.options.clone(),
        Arc::clone(&client.registry),
        Arc::clone(&client.hooks),
        Arc::clone(&client.guardrails),
        Arc::clone(&client.http),
    )
}

pub(crate) fn graph_from_py(
    spec: &Bound<'_, PyAny>,
    input: &Bound<'_, PyAny>,
) -> PyResult<(Graph, Value)> {
    let spec_val = json_bridge::py_to_json(spec.clone())?;
    let input = json_bridge::py_to_json(input.clone())?;
    let spec =
        GraphSpec::from_value(spec_val).map_err(|err| PyValueError::new_err(err.to_string()))?;
    let graph = Graph::from_spec(spec).map_err(|err| PyValueError::new_err(err.to_string()))?;
    Ok((graph, input))
}

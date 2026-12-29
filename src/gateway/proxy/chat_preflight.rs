use super::*;

/// Map an OpenAI-shaped request to [`ChatOptions`] for upstream provider calls.
pub fn chat_options_from_request(req: &ChatCompletionRequest, request_id: &str) -> ChatOptions {
    let mut options = ChatOptions {
        base_url: "https://api.openai.com".into(),
        api_key: SecretString::from(String::new()),
        model: req.model.clone(),
        max_tool_rounds: 0,
        system_prompt: None,
        temperature: req.temperature,
        top_p: req.top_p,
        n: req.n,
        max_completion_tokens: req.max_completion_tokens,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        stop: req.stop.clone(),
        response_format: req.response_format.clone(),
        tool_choice: req.tool_choice.clone(),
        parallel_tool_calls: req.parallel_tool_calls,
        logprobs: req.logprobs,
        top_logprobs: req.top_logprobs,
        seed: req.seed,
        store: req.store,
        service_tier: req.service_tier.clone(),
        reasoning_effort: req.reasoning_effort.clone(),
        ..ChatOptions::default()
    };
    options.request_id = Some(request_id.to_string());
    if !req.extra.is_empty() {
        options.extra_json = Some(Value::Object(
            req.extra
                .clone()
                .into_iter()
                .collect::<serde_json::Map<String, Value>>(),
        ));
    }
    options
}

pub(super) fn tool_specs_from_request(req: &ChatCompletionRequest) -> Option<Vec<ToolSpec>> {
    req.tools.as_ref().map(|tools| {
        tools
            .iter()
            .map(|t| ToolSpec {
                name: t.function.name.clone(),
                parameters_schema: t.function.parameters.clone(),
                description: t.function.description.clone(),
                static_tool: false,
            })
            .collect()
    })
}

pub(super) fn usage_from_compat(usage: &crate::openai::Usage) -> proto::Usage {
    crate::usage::usage_from_compat(usage)
}

pub(super) fn chat_error_to_gateway(err: ChatError) -> GatewayError {
    match err {
        ChatError::Credentials(e) => GatewayError::upstream(e.to_string()),
        ChatError::Http(e) => GatewayError::upstream(e.to_string()),
        ChatError::Api(msg) => GatewayError::upstream(msg),
        ChatError::Serde(e) => GatewayError::upstream(e.to_string()),
        ChatError::UnsupportedProvider(provider) => GatewayError::bad_request(format!(
            "provider {provider} does not support chat completions; use POST /v1/systemone"
        )),
        ChatError::UnsupportedModelCapability(capability) => GatewayError::bad_request(format!(
            "{capability} model cannot be used for chat; use POST /v1/embeddings"
        )),
        other => GatewayError::upstream(other.to_string()),
    }
}

/// Validate model access and reserve budget before proxying.
#[cfg(test)]
pub fn preflight(
    db: &Database,
    auth: &AuthContext,
    user_id: &str,
    model: &str,
    request_id: &str,
    estimate_usd: f64,
    skip_allowlist: bool,
) -> GatewayResult<()> {
    preflight_with_held(
        db,
        auth,
        user_id,
        model,
        request_id,
        estimate_usd,
        skip_allowlist,
    )
    .map(|_| ())
}

pub(super) fn validate_model_access(
    auth: &AuthContext,
    model: &str,
    skip_allowlist: bool,
) -> GatewayResult<()> {
    if !auth.is_master {
        if !model.contains(':') {
            return Err(GatewayError::forbidden(format!(
                "model must use provider:model format (e.g. openai:gpt-4o-mini); got {model}"
            )));
        }
        if !skip_allowlist {
            let patterns = auth.allowed_models.as_deref().unwrap_or(&[]);
            if !model_access::is_allowed(model, patterns) {
                return Err(GatewayError::forbidden(format!(
                    "model {model} is not allowed for this API key"
                )));
            }
        }
    }
    Ok(())
}

pub(super) fn reserve_budget_for_preflight(
    db: &Database,
    user_id: &str,
    request_id: &str,
    estimate_usd: f64,
) -> GatewayResult<bool> {
    match db.reserve_budget_with_held(user_id, request_id, estimate_usd) {
        Err(GatewayError::WithStatus { status, .. }) if status == StatusCode::NOT_FOUND => Err(
            GatewayError::bad_request(format!("user {user_id} does not exist")),
        ),
        result => result,
    }
}

pub(super) fn preflight_with_held(
    db: &Database,
    auth: &AuthContext,
    user_id: &str,
    model: &str,
    request_id: &str,
    estimate_usd: f64,
    skip_allowlist: bool,
) -> GatewayResult<bool> {
    validate_model_access(auth, model, skip_allowlist)?;
    reserve_budget_for_preflight(db, user_id, request_id, estimate_usd)
}

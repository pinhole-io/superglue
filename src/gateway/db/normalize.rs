use super::profile::validate_profile_models;
use super::*;

pub(super) fn ensure_profile_policy(
    allowed_models: &[String],
    routes: &[ProfileRouteStep],
) -> GatewayResult<()> {
    if !allowed_models.is_empty() {
        validate_profile_models(allowed_models)?;
    }
    if allowed_models.is_empty() && routes.is_empty() {
        return Err(GatewayError::bad_request(
            "profile needs allowed_models or routes",
        ));
    }
    Ok(())
}

pub(super) fn normalize_profile_routes(
    routes: &[ProfileRouteStep],
) -> GatewayResult<Vec<ProfileRouteStep>> {
    if routes.len() > MAX_PROFILE_ROUTES {
        return Err(GatewayError::bad_request(format!(
            "routes is limited to {MAX_PROFILE_ROUTES} steps"
        )));
    }
    let mut out = Vec::with_capacity(routes.len());
    let mut previous_cap: Option<f64> = None;
    for (index, step) in routes.iter().enumerate() {
        let model = step.model.trim();
        let (provider, rest) = model.split_once(':').unwrap_or(("", ""));
        if provider.is_empty() || rest.is_empty() || model.contains('*') {
            return Err(GatewayError::bad_request(format!(
                "route model must be an exact provider:model; got {model}"
            )));
        }
        let last = index + 1 == routes.len();
        let until_usd = match step.until_usd {
            None if last => None,
            None => {
                return Err(GatewayError::bad_request(
                    "only the last route step may omit until_usd",
                ));
            }
            Some(cap) if cap.is_finite() && cap > 0.0 => {
                if previous_cap.is_some_and(|previous| cap <= previous) {
                    return Err(GatewayError::bad_request("until_usd values must increase"));
                }
                previous_cap = Some(cap);
                Some(cap)
            }
            Some(_) => {
                return Err(GatewayError::bad_request(
                    "until_usd must be a finite number greater than 0",
                ));
            }
        };
        let reasoning_effort = match step.reasoning_effort.as_deref().map(str::trim) {
            None | Some("") => None,
            Some(effort) => {
                let parsed = crate::chat::reasoning::ReasoningEffort::parse(effort).ok_or_else(|| {
                    GatewayError::bad_request(format!(
                        "reasoning_effort must be one of none, minimal, low, medium, high, xhigh, max; got {effort}"
                    ))
                })?;
                Some(parsed.as_api_str().to_string())
            }
        };
        out.push(ProfileRouteStep {
            model: model.to_string(),
            until_usd,
            reasoning_effort,
        });
    }
    Ok(out)
}

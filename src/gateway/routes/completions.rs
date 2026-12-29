//! Chat completions and model listing routes.

use std::sync::Arc;

use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};

use crate::gateway::GatewayState;
use crate::gateway::auth::Auth;
use crate::gateway::error::GatewayError;
use crate::gateway::model_catalog;
use crate::gateway::proxy::{self, GatewayCompletionBody};

pub async fn chat_completions(
    State(state): State<Arc<GatewayState>>,
    Auth(auth): Auth,
    Json(body): Json<GatewayCompletionBody>,
) -> Result<Response, GatewayError> {
    let stream = body.completion.stream.unwrap_or(false);
    if stream {
        let byte_stream = proxy::proxy_completion_stream(&state, auth, body).await?;
        let body = Body::from_stream(byte_stream);
        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream")
            .header(header::CACHE_CONTROL, "no-cache")
            .body(body)
            .map_err(|err| GatewayError::Internal(err.to_string()))
    } else {
        let (bytes, _request_id) = proxy::proxy_completion(&state, &auth, body).await?;
        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(bytes))
            .map_err(|err| GatewayError::Internal(err.to_string()))
    }
}

pub async fn list_models(
    State(state): State<Arc<GatewayState>>,
    Auth(auth): Auth,
) -> Result<impl IntoResponse, GatewayError> {
    if !auth.is_master {
        let user_id = auth.user_id.clone();
        if let Some(models) = state
            .db
            .run_blocking(move |db| db.route_models_for_user(&user_id))
            .await?
        {
            return Ok(Json(serde_json::json!({
                "object": "list",
                "data": model_catalog::entries_for_ids(&models),
                "refreshed_at": state.catalog.refreshed_at_ms(),
            })));
        }
    }
    let master = state.config.master_key_exposed().to_string();
    let proxies = state
        .db
        .run_blocking(move |db| crate::gateway::proxy_provider::enabled_list_targets(db, &master))
        .await?;
    let data = model_catalog::list_gateway_models(
        &state.http,
        &state.proxy_http,
        &state.credentials,
        &auth,
        Some(&state.catalog),
        &proxies,
    )
    .await?;
    Ok(Json(serde_json::json!({
        "object": "list",
        "data": data,
        "refreshed_at": state.catalog.refreshed_at_ms(),
    })))
}

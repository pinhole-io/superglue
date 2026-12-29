//! OpenAI Responses API proxy route.

use std::sync::Arc;

use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::Response;

use crate::gateway::GatewayState;
use crate::gateway::auth::Auth;
use crate::gateway::error::GatewayError;
use crate::gateway::proxy::{self, GatewayResponsesBody};

pub async fn create_response(
    State(state): State<Arc<GatewayState>>,
    Auth(auth): Auth,
    Json(body): Json<GatewayResponsesBody>,
) -> Result<Response, GatewayError> {
    let stream = body.stream.unwrap_or(false);
    if stream {
        let byte_stream = proxy::proxy_response_stream(&state, auth, body).await?;
        let body = Body::from_stream(byte_stream);
        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream")
            .header(header::CACHE_CONTROL, "no-cache")
            .body(body)
            .map_err(|err| GatewayError::Internal(err.to_string()))
    } else {
        let (bytes, _request_id) = proxy::proxy_response(&state, &auth, body).await?;
        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(bytes))
            .map_err(|err| GatewayError::Internal(err.to_string()))
    }
}

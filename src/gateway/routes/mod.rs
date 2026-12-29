//! HTTP route handlers.

pub mod admin;
pub mod audio;
pub mod completions;
pub mod decisions;
pub mod embeddings;
pub mod health;
pub mod proxy_providers;
pub mod responses;
pub mod systemone;

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;

use axum::Router;
use axum::extract::{ConnectInfo, DefaultBodyLimit, Path, Request, State};
use axum::http::header;
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, patch, post};
use rust_embed::Embed;

use crate::gateway::GatewayState;
use crate::gateway::auth::{
    AuthContext, authenticate_hashed_with_expiry, extract_raw_key_str, hash_key, hashes_equal,
    master_auth_context,
};
use crate::gateway::error::GatewayError;

/// Build the full gateway router.
pub fn router(state: Arc<GatewayState>) -> Router {
    let public = Router::new()
        .route("/health", get(health::liveness))
        .route("/health/ready", get(health::readiness))
        .route("/admin", get(admin_index))
        .route("/admin/", get(admin_index))
        .route("/admin/{*path}", get(admin_asset))
        .with_state(state.clone());

    let proxy = Router::new()
        .route("/v1/chat/completions", post(completions::chat_completions))
        .route("/v1/responses", post(responses::create_response))
        .route("/v1/embeddings", post(embeddings::create_embedding))
        .route("/v1/models", get(completions::list_models))
        .route("/v1/audio/transcriptions", post(audio::transcribe))
        .route("/v1/speech/transcriptions", post(audio::transcribe))
        .route("/v1/systemone", post(systemone::evaluate))
        .route("/v1/decisions", post(decisions::evaluate))
        .layer(DefaultBodyLimit::max(32 * 1024 * 1024))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            auth_middleware,
        ))
        .with_state(state.clone());

    let admin = Router::new()
        .route("/v1/keys", post(admin::create_key).get(admin::list_keys))
        .route(
            "/v1/keys/{id}",
            patch(admin::update_key).delete(admin::delete_key),
        )
        .route("/v1/users", post(admin::create_user).get(admin::list_users))
        .route(
            "/v1/users/{id}",
            patch(admin::update_user).delete(admin::delete_user),
        )
        .route(
            "/v1/budgets",
            post(admin::create_budget).get(admin::list_budgets),
        )
        .route(
            "/v1/budgets/{id}",
            patch(admin::update_budget).delete(admin::delete_budget),
        )
        .route(
            "/v1/profiles",
            post(admin::create_profile).get(admin::list_profiles),
        )
        .route(
            "/v1/profiles/{id}",
            patch(admin::update_profile).delete(admin::delete_profile),
        )
        .route("/v1/usage", get(admin::list_usage))
        .route("/v1/usage/summary", get(admin::usage_summary))
        .route("/v1/usage/zero-cost", delete(admin::delete_zero_cost_usage))
        .route("/v1/budget-resets", get(admin::list_budget_resets))
        .route("/v1/providers", get(admin::list_providers))
        .route(
            "/v1/proxy-providers",
            post(proxy_providers::create_proxy_provider).get(proxy_providers::list_proxy_providers),
        )
        .route(
            "/v1/proxy-providers/{slug}",
            patch(proxy_providers::update_proxy_provider)
                .delete(proxy_providers::delete_proxy_provider),
        )
        .route("/v1/models/refresh", post(admin::refresh_models));
    #[cfg(feature = "capture")]
    let admin = admin
        .route(
            "/v1/capture/status",
            get(crate::gateway::capture::capture_status),
        )
        .route(
            "/v1/capture/records",
            get(crate::gateway::capture::list_capture_records),
        )
        .route(
            "/v1/capture/records/{request_id}",
            get(crate::gateway::capture::get_capture_record),
        )
        .route(
            "/v1/capture/sync",
            post(crate::gateway::capture::sync_capture),
        );
    let admin = admin
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            admin_auth_middleware,
        ))
        .with_state(state.clone());

    Router::new().merge(public).merge(proxy).merge(admin)
}

#[derive(Embed)]
#[folder = "gateway-admin/dist/"]
struct AdminAssets;

async fn admin_index() -> Response {
    admin_asset_response("index.html")
}

async fn admin_asset(Path(path): Path<String>) -> Response {
    admin_asset_response(&path)
}

fn admin_asset_response(requested: &str) -> Response {
    let asset = AdminAssets::get(requested).or_else(|| {
        (!requested.contains('.'))
            .then(|| AdminAssets::get("index.html"))
            .flatten()
    });
    let Some(asset) = asset else {
        return (
            axum::http::StatusCode::NOT_FOUND,
            "Gateway admin UI is not built. Run `cd gateway-admin && npm ci && npm run build`.",
        )
            .into_response();
    };
    let content_type = match requested.rsplit('.').next().unwrap_or_default() {
        "css" => "text/css; charset=utf-8",
        "js" => "text/javascript; charset=utf-8",
        "json" => "application/json",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "woff" | "woff2" => "font/woff2",
        _ => "text/html; charset=utf-8",
    };
    (
        [
            (header::CONTENT_TYPE, content_type),
            (
                header::CONTENT_SECURITY_POLICY,
                "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'",
            ),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
            (header::X_FRAME_OPTIONS, "DENY"),
            (header::REFERRER_POLICY, "no-referrer"),
        ],
        asset.data,
    )
        .into_response()
}

fn peer_ip(req: &Request) -> IpAddr {
    req.extensions()
        .get::<ConnectInfo<crate::gateway::PeerAddr>>()
        .map(|info| info.0.0.ip())
        .or_else(|| {
            req.extensions()
                .get::<ConnectInfo<SocketAddr>>()
                .map(|info| info.0.ip())
        })
        .unwrap_or(IpAddr::V4(Ipv4Addr::UNSPECIFIED))
}

async fn auth_middleware(
    State(state): State<Arc<GatewayState>>,
    mut req: Request,
    next: Next,
) -> Result<Response, GatewayError> {
    let ctx = authenticate_request(&state, req.headers(), peer_ip(&req)).await?;
    req.extensions_mut().insert(ctx);
    Ok(next.run(req).await)
}

async fn admin_auth_middleware(
    State(state): State<Arc<GatewayState>>,
    mut req: Request,
    next: Next,
) -> Result<Response, GatewayError> {
    let ctx = authenticate_request(&state, req.headers(), peer_ip(&req)).await?;
    crate::gateway::auth::require_master(&ctx)?;
    req.extensions_mut().insert(ctx);
    Ok(next.run(req).await)
}

async fn authenticate_request(
    state: &GatewayState,
    headers: &axum::http::HeaderMap,
    ip: IpAddr,
) -> Result<AuthContext, GatewayError> {
    let raw = match extract_raw_key_str(headers) {
        Ok(raw) => raw,
        Err(err) => {
            state.auth_failures.record_failure(ip)?;
            return Err(err);
        }
    };
    let candidate = hash_key(raw);
    let master_key_hash = state.master_key_hash;
    if hashes_equal(&candidate, &master_key_hash) {
        return Ok(master_auth_context());
    }
    match state.auth_cache.get(&candidate) {
        Ok(Some(cached)) => return Ok(cached),
        Ok(None) => {}
        Err(err) => {
            state.auth_failures.record_failure(ip)?;
            return Err(err);
        }
    }
    let (context, expires_at) = match state
        .db
        .run_blocking(move |db| authenticate_hashed_with_expiry(db, &candidate, &master_key_hash))
        .await
    {
        Ok(result) => result,
        Err(err) => {
            state.auth_failures.record_failure(ip)?;
            return Err(err);
        }
    };
    state
        .auth_cache
        .insert(candidate, context.clone(), expires_at)?;
    Ok(context)
}

pub(crate) fn json_ok<T: serde::Serialize>(value: T) -> impl axum::response::IntoResponse {
    axum::Json(value)
}

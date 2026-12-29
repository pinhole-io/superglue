//! Admin REST routes (master key only).

use std::sync::Arc;

use axum::Json;
use axum::extract::{Path, Query, State};
use serde::Deserialize;

use crate::gateway::GatewayState;
use crate::gateway::auth::Auth;
use crate::gateway::db::{
    CreateProfileParams, ProfileRouteStep, UpdateProfileParams, UsageSummaryGroupBy,
};
use crate::gateway::error::{GatewayError, GatewayResult};
use crate::gateway::routes::json_ok;
use crate::providers::ProviderId;
use secrecy::ExposeSecret;

mod budget;

pub use budget::{
    create_budget, delete_budget, delete_profile, delete_user, delete_zero_cost_usage,
    list_budget_resets, list_budgets, list_providers, list_usage, refresh_models, update_budget,
    usage_summary,
};

mod double_option {
    use serde::{Deserialize, Deserializer};

    pub fn deserialize<'de, D, T>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
    where
        D: Deserializer<'de>,
        T: Deserialize<'de>,
    {
        Ok(Some(Option::deserialize(deserializer)?))
    }
}

#[derive(Debug, Deserialize)]
pub struct CreateKeyBody {
    pub name: Option<String>,
    pub user_id: String,
    #[serde(default)]
    pub allowed_models: Vec<String>,
    pub expires_at: Option<String>,
    pub metadata: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
pub struct UpdateKeyBody {
    pub active: Option<bool>,
    pub allowed_models: Option<Vec<String>>,
    #[serde(default, deserialize_with = "double_option::deserialize")]
    pub expires_at: Option<Option<String>>,
    pub metadata: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
pub struct CreateUserBody {
    pub user_id: String,
    pub alias: Option<String>,
    pub profile_id: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct UpdateUserBody {
    pub alias: Option<String>,
    #[serde(default, deserialize_with = "double_option::deserialize")]
    pub profile_id: Option<Option<String>>,
}

#[derive(Debug, Deserialize)]
pub struct CreateProfileBody {
    pub name: String,
    pub description: Option<String>,
    #[serde(default)]
    pub allowed_models: Vec<String>,
    #[serde(default)]
    pub routes: Vec<ProfileRouteStep>,
    pub budget_id: Option<String>,
    pub max_reasoning_effort: Option<String>,
    #[serde(default = "default_enabled")]
    pub enabled: bool,
}

#[derive(Debug, Deserialize)]
pub struct UpdateProfileBody {
    pub name: Option<String>,
    #[serde(default, deserialize_with = "double_option::deserialize")]
    pub description: Option<Option<String>>,
    pub allowed_models: Option<Vec<String>>,
    pub routes: Option<Vec<ProfileRouteStep>>,
    #[serde(default, deserialize_with = "double_option::deserialize")]
    pub budget_id: Option<Option<String>>,
    #[serde(default, deserialize_with = "double_option::deserialize")]
    pub max_reasoning_effort: Option<Option<String>>,
    pub enabled: Option<bool>,
}

fn default_enabled() -> bool {
    true
}

#[derive(Debug, Deserialize)]
pub struct CreateBudgetBody {
    pub max_budget: f64,
    pub duration_sec: i64,
    #[serde(default = "default_enforce")]
    pub enforce: bool,
}

#[derive(Debug, Deserialize)]
pub struct UpdateBudgetBody {
    pub max_budget: Option<f64>,
    pub duration_sec: Option<i64>,
    pub enforce: Option<bool>,
}

fn default_enforce() -> bool {
    true
}

#[derive(Debug, Deserialize)]
pub struct UsageQuery {
    pub user_id: Option<String>,
    pub key_id: Option<String>,
    #[serde(default = "default_limit")]
    pub limit: u32,
}

fn default_limit() -> u32 {
    100
}

pub async fn create_key(
    State(state): State<Arc<GatewayState>>,
    Auth(_auth): Auth,
    Json(body): Json<CreateKeyBody>,
) -> GatewayResult<impl axum::response::IntoResponse> {
    if body.user_id.is_empty() {
        return Err(GatewayError::bad_request("user_id is required"));
    }
    let name = body.name.clone();
    let user_id = body.user_id.clone();
    let mut allowed_models = body.allowed_models.clone();
    let expires_at = body.expires_at.clone();
    let mut metadata = body.metadata.clone();
    let (result, resolved_models) = state
        .db
        .run_blocking(move |db| {
            if allowed_models.is_empty() {
                let Some(profile) = db.enabled_profile_for_user(&user_id)? else {
                    return Err(GatewayError::bad_request(
                        "allowed_models must contain at least one pattern (or assign an enabled profile to the user)",
                    ));
                };
                if profile.allowed_models.is_empty() && profile.routes.is_empty() {
                    return Err(GatewayError::bad_request(
                        "allowed_models must contain at least one pattern (or assign an enabled profile to the user)",
                    ));
                }
                allowed_models = profile.allowed_models.clone();
                if let Some(effort) = profile.max_reasoning_effort.as_deref() {
                    match metadata.as_mut() {
                        Some(serde_json::Value::Object(map)) => {
                            map.entry("max_reasoning_effort")
                                .or_insert_with(|| serde_json::Value::String(effort.to_string()));
                        }
                        None => {
                            metadata = Some(serde_json::json!({ "max_reasoning_effort": effort }));
                        }
                        Some(_) => {
                            metadata = Some(serde_json::json!({ "max_reasoning_effort": effort }));
                        }
                    }
                }
            }
            let metadata_json = metadata
                .as_ref()
                .map(serde_json::to_string)
                .transpose()
                .map_err(|e| GatewayError::bad_request(e.to_string()))?;
            let result = db.create_api_key(
                name.as_deref(),
                &user_id,
                &allowed_models,
                expires_at.as_deref(),
                metadata_json.as_deref(),
            )?;
            Ok((result, allowed_models))
        })
        .await?;
    Ok(json_ok(serde_json::json!({
        "id": result.id,
        "key": result.plaintext_key,
        "key_prefix": result.key_prefix,
        "user_id": body.user_id,
        "allowed_models": resolved_models,
    })))
}

pub async fn list_keys(
    State(state): State<Arc<GatewayState>>,
    Auth(_auth): Auth,
) -> GatewayResult<impl axum::response::IntoResponse> {
    let keys = state.db.run_blocking(|db| db.list_api_keys()).await?;
    Ok(json_ok(serde_json::json!({ "keys": keys })))
}

pub async fn update_key(
    State(state): State<Arc<GatewayState>>,
    Auth(_auth): Auth,
    Path(id): Path<String>,
    Json(body): Json<UpdateKeyBody>,
) -> GatewayResult<impl axum::response::IntoResponse> {
    let expires = body.expires_at.clone();
    let allowed_models = body.allowed_models.clone();
    let active = body.active;
    let metadata = body.metadata.clone();
    let key_id = id.clone();
    let key = state
        .db
        .run_blocking(move |db| {
            let expires = expires.as_ref().map(|v| v.as_deref());
            let metadata = metadata.map(Some);
            db.update_api_key(&id, active, allowed_models.as_deref(), expires, metadata)
        })
        .await?;
    state.auth_cache.invalidate_key(&key_id)?;
    Ok(json_ok(key))
}

pub async fn delete_key(
    State(state): State<Arc<GatewayState>>,
    Auth(_auth): Auth,
    Path(id): Path<String>,
) -> GatewayResult<impl axum::response::IntoResponse> {
    let deleted_id = id.clone();
    state
        .db
        .run_blocking(move |db| db.delete_api_key(&id))
        .await?;
    state.auth_cache.invalidate_key(&deleted_id)?;
    Ok(json_ok(serde_json::json!({ "deleted": deleted_id })))
}

pub async fn create_user(
    State(state): State<Arc<GatewayState>>,
    Auth(_auth): Auth,
    Json(body): Json<CreateUserBody>,
) -> GatewayResult<impl axum::response::IntoResponse> {
    let user_id = body.user_id.clone();
    let alias = body.alias.clone();
    let profile_id = body.profile_id.clone();
    let user = state
        .db
        .run_blocking(move |db| db.create_user(&user_id, alias.as_deref(), profile_id.as_deref()))
        .await?;
    Ok(json_ok(user))
}

pub async fn list_users(
    State(state): State<Arc<GatewayState>>,
    Auth(_auth): Auth,
) -> GatewayResult<impl axum::response::IntoResponse> {
    let users = state.db.run_blocking(|db| db.list_users()).await?;
    Ok(json_ok(serde_json::json!({ "users": users })))
}

pub async fn update_user(
    State(state): State<Arc<GatewayState>>,
    Auth(_auth): Auth,
    Path(id): Path<String>,
    Json(body): Json<UpdateUserBody>,
) -> GatewayResult<impl axum::response::IntoResponse> {
    let alias_owned = body.alias.clone();
    let profile_owned = body.profile_id.clone();
    let user = state
        .db
        .run_blocking(move |db| {
            let alias_update = alias_owned.as_ref().map(|a| Some(a.as_str()));
            let profile_update = profile_owned.as_ref().map(|p| p.as_deref());
            db.update_user(&id, alias_update, profile_update)
        })
        .await?;
    Ok(json_ok(user))
}

pub async fn create_profile(
    State(state): State<Arc<GatewayState>>,
    Auth(_auth): Auth,
    Json(body): Json<CreateProfileBody>,
) -> GatewayResult<impl axum::response::IntoResponse> {
    let name = body.name.clone();
    let description = body.description.clone();
    let allowed_models = body.allowed_models.clone();
    let routes = body.routes.clone();
    let budget_id = body.budget_id.clone();
    let max_reasoning_effort = body.max_reasoning_effort.clone();
    let enabled = body.enabled;
    let profile = state
        .db
        .run_blocking(move |db| {
            db.create_profile(CreateProfileParams {
                name: &name,
                description: description.as_deref(),
                allowed_models: &allowed_models,
                routes: &routes,
                budget_id: budget_id.as_deref(),
                max_reasoning_effort: max_reasoning_effort.as_deref(),
                enabled,
            })
        })
        .await?;
    Ok(json_ok(profile))
}

pub async fn list_profiles(
    State(state): State<Arc<GatewayState>>,
    Auth(_auth): Auth,
) -> GatewayResult<impl axum::response::IntoResponse> {
    let profiles = state.db.run_blocking(|db| db.list_profiles()).await?;
    Ok(json_ok(serde_json::json!({ "profiles": profiles })))
}

pub async fn update_profile(
    State(state): State<Arc<GatewayState>>,
    Auth(_auth): Auth,
    Path(id): Path<String>,
    Json(body): Json<UpdateProfileBody>,
) -> GatewayResult<impl axum::response::IntoResponse> {
    let name = body.name.clone();
    let description = body.description.clone();
    let allowed_models = body.allowed_models.clone();
    let routes = body.routes.clone();
    let budget_id = body.budget_id.clone();
    let max_reasoning_effort = body.max_reasoning_effort.clone();
    let enabled = body.enabled;
    let profile = state
        .db
        .run_blocking(move |db| {
            db.update_profile(UpdateProfileParams {
                profile_id: &id,
                name: name.as_deref(),
                description: description.as_ref().map(|d| d.as_deref()),
                allowed_models: allowed_models.as_deref(),
                routes: routes.as_deref(),
                budget_id: budget_id.as_ref().map(|b| b.as_deref()),
                max_reasoning_effort: max_reasoning_effort.as_ref().map(|e| e.as_deref()),
                enabled,
            })
        })
        .await?;
    Ok(json_ok(profile))
}

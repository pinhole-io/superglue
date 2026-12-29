//! HTTP client for remote gateway admin commands.

use std::time::Duration;

use reqwest::Client;
use secrecy::{ExposeSecret, SecretString};
use serde::Deserialize;
use serde::de::DeserializeOwned;

use crate::gateway::db::{
    ApiKeyListItem, BudgetRecord, CreateProfileParams, ProfileRecord, ProfileRouteStep,
    ProxyProviderRecord, UpdateProfileParams, UsageRecord, UserRecord,
};
use crate::gateway::error::{GatewayError, GatewayResult};

mod json_post;
mod usage_proxy;
mod user_profile;

/// Admin API client for a running gateway server.
pub struct RemoteClient {
    base_url: String,
    master_key: SecretString,
    http: Client,
}

#[derive(Debug, Deserialize)]
struct UsersResponse {
    users: Vec<UserRecord>,
}

#[derive(Debug, Deserialize)]
struct KeysResponse {
    keys: Vec<ApiKeyListItem>,
}

#[derive(Debug, Deserialize)]
struct BudgetsResponse {
    budgets: Vec<BudgetRecord>,
}

#[derive(Debug, Deserialize)]
struct ProfilesResponse {
    profiles: Vec<ProfileRecord>,
}

#[derive(Debug, Deserialize)]
pub struct DeleteProfileResult {
    pub deleted: String,
    pub users_cleared: u32,
}

#[derive(Debug, Deserialize)]
struct UsageResponse {
    usage: Vec<UsageRecord>,
}

#[derive(Debug, Deserialize)]
struct ErrorBody {
    error: ErrorDetail,
}

#[derive(Debug, Deserialize)]
pub struct DeleteUserResult {
    pub deleted: String,
    pub keys_deleted: u32,
}

#[derive(Debug, Deserialize)]
struct ErrorDetail {
    message: String,
}

async fn parse_json<T: DeserializeOwned>(resp: reqwest::Response) -> GatewayResult<T> {
    if resp.status().is_success() {
        resp.json()
            .await
            .map_err(|e| GatewayError::Internal(format!("invalid JSON response: {e}")))
    } else {
        let status = resp.status();
        let message = error_message(resp).await;
        Err(GatewayError::Internal(format!("HTTP {status}: {message}")))
    }
}

async fn error_message(resp: reqwest::Response) -> String {
    resp.json::<ErrorBody>()
        .await
        .map(|b| b.error.message)
        .unwrap_or_else(|_| "request failed".into())
}

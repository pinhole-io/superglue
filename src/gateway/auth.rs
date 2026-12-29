//! Authentication helpers for master and virtual API keys.

use std::collections::HashMap;
use std::net::IpAddr;
use std::num::NonZeroU32;
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

use axum::extract::FromRequestParts;
use axum::http::request::Parts;
use chrono::{DateTime, Utc};
use governor::{DefaultKeyedRateLimiter, Quota, RateLimiter};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

use crate::gateway::db::{ApiKeyRecord, Database};
use crate::gateway::error::{GatewayError, GatewayResult};

const AUTH_FAILURES_PER_MINUTE: NonZeroU32 = match NonZeroU32::new(20) {
    Some(value) => value,
    None => panic!("auth rate limit must be nonzero"),
};
const AUTH_FAILURE_BURST: NonZeroU32 = match NonZeroU32::new(10) {
    Some(value) => value,
    None => panic!("auth burst must be nonzero"),
};
const AUTH_LIMITER_RETAIN_THRESHOLD: usize = 4096;
const MAX_AUTH_CACHE_ENTRIES: usize = 8192;

/// Per-source-IP limiter for failed gateway authentication attempts.
#[derive(Clone)]
pub(crate) struct AuthFailureLimiter {
    inner: Arc<DefaultKeyedRateLimiter<IpAddr>>,
}

impl Default for AuthFailureLimiter {
    fn default() -> Self {
        Self::new()
    }
}

impl AuthFailureLimiter {
    #[must_use]
    pub(crate) fn new() -> Self {
        let quota = Quota::per_minute(AUTH_FAILURES_PER_MINUTE).allow_burst(AUTH_FAILURE_BURST);
        Self {
            inner: Arc::new(RateLimiter::keyed(quota)),
        }
    }

    /// Consume one failure token for `ip`; returns `429` once exhausted.
    pub(crate) fn record_failure(&self, ip: IpAddr) -> GatewayResult<()> {
        if self.inner.len() > AUTH_LIMITER_RETAIN_THRESHOLD {
            self.inner.retain_recent();
        }
        if self.inner.check_key(&ip).is_err() {
            return Err(GatewayError::rate_limited(
                "too many failed authentication attempts",
            ));
        }
        Ok(())
    }
}

/// Cached virtual-key auth. Keyed by SHA-256 of the raw key.
#[derive(Clone, Default)]
pub(crate) struct AuthCache {
    inner: Arc<RwLock<HashMap<[u8; 32], CachedAuth>>>,
}

#[derive(Clone)]
enum CachedExpiry {
    Parsed(DateTime<Utc>),
    Raw(String),
}

impl CachedExpiry {
    fn from_raw(raw: String) -> Self {
        match DateTime::parse_from_rfc3339(&raw) {
            Ok(dt) => Self::Parsed(dt.with_timezone(&Utc)),
            Err(_) => Self::Raw(raw),
        }
    }

    fn is_past(&self, now: DateTime<Utc>) -> bool {
        match self {
            Self::Parsed(dt) => *dt <= now,
            Self::Raw(raw) => raw.as_str() <= now.to_rfc3339().as_str(),
        }
    }
}

#[derive(Clone)]
struct CachedAuth {
    context: AuthContext,
    expires_at: Option<CachedExpiry>,
}

impl AuthCache {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn read(&self) -> GatewayResult<RwLockReadGuard<'_, HashMap<[u8; 32], CachedAuth>>> {
        self.inner
            .read()
            .map_err(|_| GatewayError::Internal("auth cache lock poisoned".into()))
    }

    fn write(&self) -> GatewayResult<RwLockWriteGuard<'_, HashMap<[u8; 32], CachedAuth>>> {
        self.inner
            .write()
            .map_err(|_| GatewayError::Internal("auth cache lock poisoned".into()))
    }

    /// Return a cached context, `None` on miss. Rejects an expired cached key.
    pub(crate) fn get(&self, hash: &[u8; 32]) -> GatewayResult<Option<AuthContext>> {
        let now = Utc::now();
        {
            let map = self.read()?;
            let Some(entry) = map.get(hash) else {
                return Ok(None);
            };
            if !entry
                .expires_at
                .as_ref()
                .is_some_and(|exp| exp.is_past(now))
            {
                return Ok(Some(entry.context.clone()));
            }
        }
        let mut map = self.write()?;
        if let Some(entry) = map.get(hash)
            && entry
                .expires_at
                .as_ref()
                .is_some_and(|exp| exp.is_past(now))
        {
            map.remove(hash);
            return Err(GatewayError::unauthorized("API key has expired"));
        }
        Ok(map.get(hash).map(|e| e.context.clone()))
    }

    pub(crate) fn insert(
        &self,
        hash: [u8; 32],
        context: AuthContext,
        expires_at: Option<String>,
    ) -> GatewayResult<()> {
        let mut map = self.write()?;
        if map.len() >= MAX_AUTH_CACHE_ENTRIES && !map.contains_key(&hash) {
            let now = Utc::now();
            map.retain(|_, entry| {
                !entry
                    .expires_at
                    .as_ref()
                    .is_some_and(|exp| exp.is_past(now))
            });
            if map.len() >= MAX_AUTH_CACHE_ENTRIES {
                map.clear();
            }
        }
        map.insert(
            hash,
            CachedAuth {
                context,
                expires_at: expires_at.map(CachedExpiry::from_raw),
            },
        );
        Ok(())
    }

    /// Drop cached entries for one key id.
    pub(crate) fn invalidate_key(&self, key_id: &str) -> GatewayResult<()> {
        self.write()?
            .retain(|_, entry| entry.context.key_id.as_deref() != Some(key_id));
        Ok(())
    }

    /// Drop cached entries for one user id.
    pub(crate) fn invalidate_user(&self, user_id: &str) -> GatewayResult<()> {
        self.write()?
            .retain(|_, entry| entry.context.user_id != user_id);
        Ok(())
    }

    /// Drop every cached key.
    #[cfg(test)]
    pub(crate) fn invalidate_all(&self) -> GatewayResult<()> {
        self.write()?.clear();
        Ok(())
    }
}

/// Resolved authentication context attached to a request.
#[derive(Debug, Clone)]
pub struct AuthContext {
    /// Virtual key id; `None` for master key requests.
    pub key_id: Option<String>,
    pub user_id: String,
    pub is_master: bool,
    /// `None` means unrestricted (master key only).
    pub allowed_models: Option<Vec<String>>,
    /// Max reasoning effort from key metadata; `None` means no cap.
    pub max_reasoning_effort: Option<String>,
}

/// Axum extractor for [`AuthContext`] populated by route middleware.
pub struct Auth(pub AuthContext);

impl std::ops::Deref for Auth {
    type Target = AuthContext;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<S: Send + Sync> FromRequestParts<S> for Auth {
    type Rejection = GatewayError;

    async fn from_request_parts(parts: &mut Parts, _state: &S) -> Result<Self, Self::Rejection> {
        parts
            .extensions
            .get::<AuthContext>()
            .cloned()
            .map(Auth)
            .ok_or_else(|| GatewayError::Internal("missing auth context".into()))
    }
}

/// Hash a raw API key with SHA-256.
#[must_use]
pub fn hash_key(raw: &str) -> [u8; 32] {
    let digest = Sha256::digest(raw.as_bytes());
    digest.into()
}

/// Constant-time comparison of two 32-byte hashes.
#[must_use]
pub fn hashes_equal(a: &[u8; 32], b: &[u8; 32]) -> bool {
    a.ct_eq(b).into()
}

/// Extract bearer token from `Authorization` or `X-Superglue-Key` header value.
#[must_use]
pub fn parse_bearer(header_value: &str) -> Option<&str> {
    let trimmed = header_value.trim();
    trimmed
        .strip_prefix("Bearer ")
        .or_else(|| trimmed.strip_prefix("bearer "))
        .map(str::trim)
}

/// Extract raw key slice from request headers (`X-Superglue-Key` preferred).
pub fn extract_raw_key_str(headers: &axum::http::HeaderMap) -> GatewayResult<&str> {
    let superglue = headers.get("X-Superglue-Key").and_then(|v| v.to_str().ok());
    let authorization = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok());

    superglue
        .or(authorization)
        .and_then(parse_bearer)
        .ok_or_else(|| GatewayError::unauthorized("missing API key"))
}

/// Authenticate a raw key against the master key hash or virtual keys in the database.
pub fn authenticate(
    db: &Database,
    raw_key: &str,
    master_key_hash: &[u8; 32],
) -> GatewayResult<AuthContext> {
    let candidate = hash_key(raw_key);
    authenticate_hashed(db, &candidate, master_key_hash)
}

/// Authenticate a pre-hashed key. The caller must perform the master-key fast path.
pub fn authenticate_hashed(
    db: &Database,
    candidate: &[u8; 32],
    master_key_hash: &[u8; 32],
) -> GatewayResult<AuthContext> {
    let (context, _) = authenticate_hashed_with_expiry(db, candidate, master_key_hash)?;
    Ok(context)
}

/// Authenticate a pre-hashed key and return the key expiry for the auth cache.
pub(crate) fn authenticate_hashed_with_expiry(
    db: &Database,
    candidate: &[u8; 32],
    master_key_hash: &[u8; 32],
) -> GatewayResult<(AuthContext, Option<String>)> {
    if hashes_equal(candidate, master_key_hash) {
        return Ok((master_auth_context(), None));
    }

    let (record, models) = db
        .lookup_api_key_with_models(candidate)?
        .ok_or_else(|| GatewayError::unauthorized("invalid API key"))?;

    validate_virtual_key(&record)?;

    let expires_at = record.expires_at.clone();
    let max_reasoning_effort = record
        .metadata_json
        .as_deref()
        .and_then(parse_max_reasoning_effort);
    Ok((
        AuthContext {
            key_id: Some(record.id),
            user_id: record.user_id,
            is_master: false,
            allowed_models: Some(models),
            max_reasoning_effort,
        },
        expires_at,
    ))
}

/// Build the context for a request authenticated by the master key.
#[must_use]
pub fn master_auth_context() -> AuthContext {
    AuthContext {
        key_id: None,
        user_id: String::new(),
        is_master: true,
        allowed_models: None,
        max_reasoning_effort: None,
    }
}

fn parse_max_reasoning_effort(metadata_json: &str) -> Option<String> {
    let value: serde_json::Value = serde_json::from_str(metadata_json).ok()?;
    value
        .get("max_reasoning_effort")
        .and_then(|v| v.as_str())
        .map(str::to_string)
}

fn expiry_is_past(expires_at: &str) -> bool {
    expires_at <= chrono::Utc::now().to_rfc3339().as_str()
}

fn validate_virtual_key(record: &ApiKeyRecord) -> GatewayResult<()> {
    if record.active == 0 {
        return Err(GatewayError::unauthorized("API key is inactive"));
    }
    if let Some(expires_at) = &record.expires_at
        && expiry_is_past(expires_at)
    {
        return Err(GatewayError::unauthorized("API key has expired"));
    }
    Ok(())
}

/// Resolve the effective user id for a proxied completion request.
pub fn resolve_user_id(auth: &AuthContext, body_user: Option<&str>) -> GatewayResult<String> {
    if auth.is_master {
        let user = body_user.filter(|u| !u.is_empty()).ok_or_else(|| {
            GatewayError::bad_request("master key requests must include a \"user\" field")
        })?;
        return Ok(user.to_string());
    }
    Ok(auth.user_id.clone())
}

/// Require master key authentication.
pub fn require_master(auth: &AuthContext) -> GatewayResult<()> {
    if auth.is_master {
        Ok(())
    } else {
        Err(GatewayError::forbidden(
            "admin endpoints require the master key",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::fixture::{Fixture as _, FixtureError as _};

    fn sample_context() -> AuthContext {
        AuthContext {
            key_id: Some("key-1".into()),
            user_id: "user-1".into(),
            is_master: false,
            allowed_models: Some(vec!["openai:*".into()]),
            max_reasoning_effort: None,
        }
    }

    #[test]
    fn parse_bearer_token() {
        assert_eq!(parse_bearer("Bearer abc"), Some("abc"));
        assert_eq!(parse_bearer("bearer xyz"), Some("xyz"));
        assert_eq!(parse_bearer("raw"), None);
    }

    #[test]
    fn auth_cache_hit_returns_context() {
        let cache = AuthCache::new();
        let hash = hash_key("sgw-test");
        cache.insert(hash, sample_context(), None).or_fail();
        let got = cache.get(&hash).or_fail().or_fail_with("cache hit");
        assert_eq!(got.user_id, "user-1");
        assert_eq!(got.key_id.as_deref(), Some("key-1"));
    }

    #[test]
    fn auth_cache_rejects_expired_entry() {
        let cache = AuthCache::new();
        let hash = hash_key("sgw-expired");
        cache
            .insert(
                hash,
                sample_context(),
                Some("2000-01-01T00:00:00+00:00".into()),
            )
            .or_fail();
        let err = cache.get(&hash).err_or_fail_with("expired key");
        assert!(err.to_string().contains("expired"));
        assert!(cache.get(&hash).or_fail().is_none());
    }

    #[test]
    fn auth_cache_invalidate_all_forces_miss() {
        let cache = AuthCache::new();
        let hash = hash_key("sgw-test");
        cache.insert(hash, sample_context(), None).or_fail();
        cache.invalidate_all().or_fail();
        assert!(cache.get(&hash).or_fail().is_none());
    }

    #[test]
    fn auth_failure_limiter_throttles_after_burst_per_ip() {
        let limiter = AuthFailureLimiter::new();
        let ip_a: IpAddr = "203.0.113.10".parse().or_fail();
        let ip_b: IpAddr = "203.0.113.11".parse().or_fail();

        for _ in 0..AUTH_FAILURE_BURST.get() {
            assert!(limiter.record_failure(ip_a).is_ok());
        }
        let blocked = limiter
            .record_failure(ip_a)
            .err_or_fail_with("should rate-limit");
        assert!(blocked.to_string().contains("too many failed"));
        assert!(limiter.record_failure(ip_b).is_ok());
    }
}

//! SQLite persistence for gateway keys, users, budgets, and usage.

use std::collections::HashMap;
use std::ops::Deref;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

use rusqlite::{Connection, OpenFlags, OptionalExtension, Transaction, params};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::gateway::auth::hash_key;
use crate::gateway::error::{GatewayError, GatewayResult};

mod api;
mod budget;
mod normalize;
mod profile;
mod provider;
mod reset;
mod route_reservation;
mod snapshot;
mod usage;
mod user;

pub use provider::{
    ActiveChatRoute, ApiKeyListItem, ApiKeyRecord, BudgetRecord, CreateKeyResult, NewProxyProvider,
    ProfileRecord, ProxyProviderRecord, ProxyProviderStored, RecordUsageParams, UsageRecord,
};
#[cfg(test)]
pub use route_reservation::select_route_step;

const SCHEMA_VERSION: i32 = 7;
const READ_POOL_SIZE: usize = 4;
const RESERVATION_TTL_MINUTES: i64 = 15;
const MAX_PROFILE_MODELS: usize = 64;
const MAX_PROFILE_ROUTES: usize = 16;

const MIGRATION_V1: &str = "
CREATE TABLE IF NOT EXISTS budgets (
    id TEXT PRIMARY KEY NOT NULL,
    max_budget REAL NOT NULL,
    duration_sec INTEGER NOT NULL,
    enforce INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY NOT NULL,
    alias TEXT,
    budget_id TEXT REFERENCES budgets(id),
    spend REAL NOT NULL DEFAULT 0.0,
    next_budget_reset_at TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS api_keys (
    id TEXT PRIMARY KEY NOT NULL,
    key_hash BLOB NOT NULL UNIQUE,
    key_prefix TEXT NOT NULL,
    name TEXT,
    user_id TEXT NOT NULL REFERENCES users(id),
    active INTEGER NOT NULL DEFAULT 1,
    expires_at TEXT,
    metadata_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS api_key_models (
    key_id TEXT NOT NULL REFERENCES api_keys(id) ON DELETE CASCADE,
    model_pattern TEXT NOT NULL,
    PRIMARY KEY (key_id, model_pattern)
);

CREATE TABLE IF NOT EXISTS usage_logs (
    id TEXT PRIMARY KEY NOT NULL,
    key_id TEXT,
    user_id TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    request_id TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS budget_reset_logs (
    id TEXT PRIMARY KEY NOT NULL,
    user_id TEXT NOT NULL,
    budget_id TEXT NOT NULL,
    previous_spend REAL NOT NULL,
    reset_at TEXT NOT NULL
);
";

const MIGRATION_V2: &str = "
CREATE INDEX IF NOT EXISTS idx_usage_logs_created_at ON usage_logs(created_at);
CREATE INDEX IF NOT EXISTS idx_usage_logs_user_created ON usage_logs(user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_usage_logs_key_created ON usage_logs(key_id, created_at);
";

const MIGRATION_V3: &str = "
CREATE TABLE IF NOT EXISTS profiles (
    id TEXT PRIMARY KEY NOT NULL,
    name TEXT NOT NULL UNIQUE,
    description TEXT,
    budget_id TEXT REFERENCES budgets(id),
    max_reasoning_effort TEXT,
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS profile_models (
    profile_id TEXT NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
    model_pattern TEXT NOT NULL,
    PRIMARY KEY (profile_id, model_pattern)
);

ALTER TABLE users ADD COLUMN profile_id TEXT REFERENCES profiles(id);
";

const MIGRATION_V4: &str = "
CREATE TABLE IF NOT EXISTS proxy_providers (
    slug TEXT PRIMARY KEY NOT NULL,
    label TEXT NOT NULL,
    base_url TEXT NOT NULL,
    api_key_nonce BLOB,
    api_key_ciphertext BLOB,
    key_suffix TEXT,
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
";

const MIGRATION_V5: &str = "
ALTER TABLE users ADD COLUMN reserved_usd REAL NOT NULL DEFAULT 0.0;
CREATE TABLE IF NOT EXISTS budget_reservations (
    request_id TEXT PRIMARY KEY NOT NULL,
    user_id TEXT NOT NULL,
    amount REAL NOT NULL,
    created_at TEXT NOT NULL
);
";

const MIGRATION_V6: &str = "
CREATE TABLE IF NOT EXISTS profile_routes (
    profile_id TEXT NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    model TEXT NOT NULL,
    until_usd REAL,
    reasoning_effort TEXT,
    PRIMARY KEY (profile_id, position)
);
";

const MIGRATION_V7: &str = "
CREATE INDEX IF NOT EXISTS idx_users_profile_id ON users(profile_id);
CREATE INDEX IF NOT EXISTS idx_users_budget_id ON users(budget_id);
CREATE INDEX IF NOT EXISTS idx_api_keys_user_id ON api_keys(user_id);
CREATE INDEX IF NOT EXISTS idx_budget_reservations_created_at ON budget_reservations(created_at);
CREATE INDEX IF NOT EXISTS idx_budget_reset_logs_user_reset ON budget_reset_logs(user_id, reset_at DESC);
CREATE INDEX IF NOT EXISTS idx_usage_logs_cost_usd ON usage_logs(cost_usd);
";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BudgetResetLogRecord {
    pub id: String,
    pub user_id: String,
    pub budget_id: String,
    pub previous_spend: f64,
    pub reset_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UsageSummaryTotals {
    pub requests: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cost_usd: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UsageSummaryRow {
    pub key: String,
    pub requests: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cost_usd: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UsageSummary {
    pub totals: UsageSummaryTotals,
    pub groups: Vec<UsageSummaryRow>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UsageSummaryGroupBy {
    User,
    Model,
    Key,
    Day,
}

impl UsageSummaryGroupBy {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "user" => Some(Self::User),
            "model" => Some(Self::Model),
            "key" => Some(Self::Key),
            "day" => Some(Self::Day),
            _ => None,
        }
    }

    fn group_sql(&self) -> &'static str {
        match self {
            Self::User => "user_id",
            Self::Model => "model",
            Self::Key => "COALESCE(key_id, '')",
            Self::Day => "substr(created_at, 1, 10)",
        }
    }
}

struct ReadPool {
    conns: Mutex<Vec<Connection>>,
    cv: Condvar,
}

impl ReadPool {
    fn open(path: &Path, size: usize) -> GatewayResult<Self> {
        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let mut conns = Vec::with_capacity(size);
        for _ in 0..size {
            let conn = Connection::open_with_flags(path, flags)?;
            conn.busy_timeout(Duration::from_secs(5))?;
            conn.execute_batch(
                "PRAGMA query_only = ON; PRAGMA cache_size = -16384; PRAGMA mmap_size = 268435456; PRAGMA temp_store = MEMORY;",
            )?;
            conns.push(conn);
        }
        Ok(Self {
            conns: Mutex::new(conns),
            cv: Condvar::new(),
        })
    }

    fn acquire(&self) -> GatewayResult<PoolReadGuard<'_>> {
        let mut guard = self
            .conns
            .lock()
            .map_err(|_| GatewayError::Internal("read pool lock poisoned".into()))?;
        loop {
            if let Some(conn) = guard.pop() {
                return Ok(PoolReadGuard {
                    pool: self,
                    conn: Some(conn),
                });
            }
            guard = self
                .cv
                .wait(guard)
                .map_err(|_| GatewayError::Internal("read pool lock poisoned".into()))?;
        }
    }
}

struct PoolReadGuard<'a> {
    pool: &'a ReadPool,
    conn: Option<Connection>,
}

impl Deref for PoolReadGuard<'_> {
    type Target = Connection;

    fn deref(&self) -> &Self::Target {
        let Some(conn) = self.conn.as_ref() else {
            unreachable!("read pool connection present");
        };
        conn
    }
}

impl Drop for PoolReadGuard<'_> {
    fn drop(&mut self) {
        if let Some(conn) = self.conn.take()
            && let Ok(mut guard) = self.pool.conns.lock()
        {
            guard.push(conn);
            self.pool.cv.notify_one();
        }
    }
}

enum DbReadGuard<'a> {
    Pool(PoolReadGuard<'a>),
    Writer(MutexGuard<'a, Connection>),
}

impl Deref for DbReadGuard<'_> {
    type Target = Connection;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Pool(g) => g,
            Self::Writer(g) => g,
        }
    }
}

/// Thread-safe SQLite handle (WAL writer + concurrent read-only pool).
#[derive(Clone)]
pub struct Database {
    conn: Arc<Mutex<Connection>>,
    read_pool: Option<Arc<ReadPool>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserRecord {
    pub id: String,
    pub alias: Option<String>,
    pub budget_id: Option<String>,
    pub profile_id: Option<String>,
    pub spend: f64,
    pub next_budget_reset_at: Option<String>,
    pub created_at: String,
}

/// One step of a profile route. Chat and Responses use the active step.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProfileRouteStep {
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub until_usd: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
}

/// Inputs for [`Database::create_profile`] and [`crate::gateway::remote::RemoteClient::create_profile`].
#[derive(Debug, Clone, Copy)]
pub struct CreateProfileParams<'a> {
    pub name: &'a str,
    pub description: Option<&'a str>,
    pub allowed_models: &'a [String],
    pub routes: &'a [ProfileRouteStep],
    pub budget_id: Option<&'a str>,
    pub max_reasoning_effort: Option<&'a str>,
    pub enabled: bool,
}

/// Inputs for [`Database::update_profile`] and [`crate::gateway::remote::RemoteClient::update_profile`].
#[derive(Debug, Clone, Copy, Default)]
pub struct UpdateProfileParams<'a> {
    pub profile_id: &'a str,
    pub name: Option<&'a str>,
    pub description: Option<Option<&'a str>>,
    pub allowed_models: Option<&'a [String]>,
    pub routes: Option<&'a [ProfileRouteStep]>,
    pub budget_id: Option<Option<&'a str>>,
    pub max_reasoning_effort: Option<Option<&'a str>>,
    pub enabled: Option<bool>,
}

#[cfg(test)]
mod tests;

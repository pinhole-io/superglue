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

/// Inputs for [`Database::record_usage`].
#[derive(Debug, Clone, Copy)]
pub struct RecordUsageParams<'a> {
    pub key_id: Option<&'a str>,
    pub user_id: &'a str,
    pub model: &'a str,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub cost_usd: f64,
    pub request_id: &'a str,
}

/// The live route step for one user, plus the profile reasoning cap.
#[derive(Debug, Clone, PartialEq)]
pub struct ActiveChatRoute {
    pub model: String,
    pub reasoning_effort: Option<String>,
    pub max_reasoning_effort: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileRecord {
    pub id: String,
    pub name: String,
    pub description: Option<String>,
    pub budget_id: Option<String>,
    pub max_reasoning_effort: Option<String>,
    pub enabled: bool,
    pub allowed_models: Vec<String>,
    #[serde(default)]
    pub routes: Vec<ProfileRouteStep>,
    pub user_count: u32,
    pub created_at: String,
}

/// Public proxy provider row. The upstream API key is never included.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProxyProviderRecord {
    pub slug: String,
    pub label: String,
    pub base_url: String,
    pub key_suffix: Option<String>,
    pub enabled: bool,
    pub created_at: String,
    pub updated_at: String,
}

/// Stored proxy provider, including the sealed upstream API key.
#[derive(Debug, Clone)]
pub struct ProxyProviderStored {
    pub slug: String,
    pub label: String,
    pub base_url: String,
    pub api_key_nonce: Option<Vec<u8>>,
    pub api_key_ciphertext: Option<Vec<u8>>,
    pub key_suffix: Option<String>,
    pub enabled: bool,
    pub created_at: String,
    pub updated_at: String,
}

impl ProxyProviderStored {
    #[must_use]
    pub fn public_record(&self) -> ProxyProviderRecord {
        ProxyProviderRecord {
            slug: self.slug.clone(),
            label: self.label.clone(),
            base_url: self.base_url.clone(),
            key_suffix: self.key_suffix.clone(),
            enabled: self.enabled,
            created_at: self.created_at.clone(),
            updated_at: self.updated_at.clone(),
        }
    }
}

/// Values written when a proxy provider is created.
pub struct NewProxyProvider {
    pub slug: String,
    pub label: String,
    pub base_url: String,
    pub api_key_nonce: Option<Vec<u8>>,
    pub api_key_ciphertext: Option<Vec<u8>>,
    pub key_suffix: Option<String>,
    pub enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BudgetRecord {
    pub id: String,
    pub max_budget: f64,
    pub duration_sec: i64,
    pub enforce: bool,
    pub created_at: String,
}

#[derive(Debug, Clone)]
pub struct ApiKeyRecord {
    pub id: String,
    pub key_prefix: String,
    pub name: Option<String>,
    pub user_id: String,
    pub active: i32,
    pub expires_at: Option<String>,
    pub metadata_json: Option<String>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiKeyListItem {
    pub id: String,
    pub key_prefix: String,
    pub name: Option<String>,
    pub user_id: String,
    pub active: bool,
    pub expires_at: Option<String>,
    pub metadata_json: Option<String>,
    pub allowed_models: Vec<String>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UsageRecord {
    pub id: String,
    pub key_id: Option<String>,
    pub user_id: String,
    pub model: String,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub cost_usd: f64,
    pub request_id: Option<String>,
    pub created_at: String,
}

#[derive(Debug, Clone)]
pub struct CreateKeyResult {
    pub id: String,
    pub plaintext_key: String,
    pub key_prefix: String,
}

impl Database {
    /// Open (or create) the database at `path` and run migrations.
    pub fn open(path: impl AsRef<Path>) -> GatewayResult<Self> {
        let path = path.as_ref();
        let conn = Connection::open(path)?;
        conn.busy_timeout(Duration::from_secs(5))?;
        conn.execute_batch("PRAGMA foreign_keys = ON;")?;
        let _: String = conn.query_row("PRAGMA journal_mode=WAL", [], |row| row.get(0))?;
        conn.execute_batch(
            "PRAGMA synchronous = NORMAL; PRAGMA temp_store = MEMORY; PRAGMA cache_size = -16384; PRAGMA mmap_size = 268435456;",
        )?;
        run_migrations(&conn)?;
        let read_pool = if path.to_str() == Some(":memory:") {
            None
        } else {
            Some(Arc::new(ReadPool::open(path, READ_POOL_SIZE)?))
        };
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
            read_pool,
        })
    }

    fn lock(&self) -> GatewayResult<MutexGuard<'_, Connection>> {
        self.conn
            .lock()
            .map_err(|_| GatewayError::Internal("database lock poisoned".into()))
    }

    fn read_conn(&self) -> GatewayResult<DbReadGuard<'_>> {
        match &self.read_pool {
            Some(pool) => Ok(DbReadGuard::Pool(pool.acquire()?)),
            None => Ok(DbReadGuard::Writer(self.lock()?)),
        }
    }

    /// Run a synchronous database operation on the blocking thread pool.
    pub async fn run_blocking<F, T>(&self, f: F) -> GatewayResult<T>
    where
        F: FnOnce(&Self) -> GatewayResult<T> + Send + 'static,
        T: Send + 'static,
    {
        let db = self.clone();
        tokio::task::spawn_blocking(move || f(&db))
            .await
            .map_err(|_| GatewayError::Internal("database task join failed".into()))?
    }

    /// Lightweight health check.
    pub fn ping(&self) -> GatewayResult<()> {
        self.read_conn()?.query_row("SELECT 1", [], |_| Ok(()))?;
        Ok(())
    }

    pub fn create_budget(
        &self,
        max_budget: f64,
        duration_sec: i64,
        enforce: bool,
    ) -> GatewayResult<BudgetRecord> {
        let conn = self.lock()?;
        let id = Uuid::new_v4().to_string();
        let created_at = chrono::Utc::now().to_rfc3339();
        conn.execute(
            "INSERT INTO budgets (id, max_budget, duration_sec, enforce, created_at) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![id, max_budget, duration_sec, i32::from(enforce), created_at],
        )?;
        Ok(BudgetRecord {
            id,
            max_budget,
            duration_sec,
            enforce,
            created_at,
        })
    }

    pub fn list_budgets(&self) -> GatewayResult<Vec<BudgetRecord>> {
        let conn = self.read_conn()?;
        let mut stmt = conn.prepare_cached(
            "SELECT id, max_budget, duration_sec, enforce, created_at FROM budgets ORDER BY created_at",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(BudgetRecord {
                id: row.get(0)?,
                max_budget: row.get(1)?,
                duration_sec: row.get(2)?,
                enforce: row.get::<_, i32>(3)? != 0,
                created_at: row.get(4)?,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    pub fn update_budget(
        &self,
        budget_id: &str,
        max_budget: Option<f64>,
        duration_sec: Option<i64>,
        enforce: Option<bool>,
    ) -> GatewayResult<BudgetRecord> {
        let conn = self.lock()?;
        if let Some(v) = max_budget {
            let n = conn.execute(
                "UPDATE budgets SET max_budget = ?1 WHERE id = ?2",
                params![v, budget_id],
            )?;
            if n == 0 {
                return Err(GatewayError::not_found(format!(
                    "budget {budget_id} not found"
                )));
            }
        }
        if let Some(v) = duration_sec {
            let n = conn.execute(
                "UPDATE budgets SET duration_sec = ?1 WHERE id = ?2",
                params![v, budget_id],
            )?;
            if n == 0 {
                return Err(GatewayError::not_found(format!(
                    "budget {budget_id} not found"
                )));
            }
        }
        if let Some(v) = enforce {
            let n = conn.execute(
                "UPDATE budgets SET enforce = ?1 WHERE id = ?2",
                params![i32::from(v), budget_id],
            )?;
            if n == 0 {
                return Err(GatewayError::not_found(format!(
                    "budget {budget_id} not found"
                )));
            }
        }
        conn.query_row(
            "SELECT id, max_budget, duration_sec, enforce, created_at FROM budgets WHERE id = ?1",
            params![budget_id],
            map_budget,
        )
        .optional()?
        .ok_or_else(|| GatewayError::not_found(format!("budget {budget_id} not found")))
    }

    /// Delete a budget tier and clear `budget_id` on users and profiles that referenced it.
    pub fn delete_budget(&self, budget_id: &str) -> GatewayResult<u32> {
        let conn = self.lock()?;
        let tx = conn.unchecked_transaction()?;
        tx.execute(
            "UPDATE profiles SET budget_id = NULL WHERE budget_id = ?1",
            params![budget_id],
        )?;
        let users_cleared = tx.execute(
            "UPDATE users SET budget_id = NULL, next_budget_reset_at = NULL WHERE budget_id = ?1",
            params![budget_id],
        )? as u32;
        let deleted = tx.execute("DELETE FROM budgets WHERE id = ?1", params![budget_id])?;
        if deleted == 0 {
            return Err(GatewayError::not_found(format!(
                "budget {budget_id} not found"
            )));
        }
        tx.commit()?;
        Ok(users_cleared)
    }

    pub fn create_user(
        &self,
        user_id: &str,
        alias: Option<&str>,
        profile_id: Option<&str>,
    ) -> GatewayResult<UserRecord> {
        let conn = self.lock()?;
        let created_at = chrono::Utc::now().to_rfc3339();
        let mut effective_budget: Option<String> = None;
        let mut effective_profile = profile_id.map(str::to_string);
        if let Some(pid) = profile_id {
            let profile = self
                .load_profile_in_conn(&conn, pid)?
                .ok_or_else(|| GatewayError::bad_request(format!("profile {pid} not found")))?;
            if !profile.enabled {
                return Err(GatewayError::bad_request(format!(
                    "profile {pid} is disabled"
                )));
            }
            effective_budget = profile.budget_id.clone();
            effective_profile = Some(pid.to_string());
        }
        let next_reset = effective_budget
            .as_deref()
            .map(|bid| compute_next_reset(&conn, bid))
            .transpose()?;
        conn.execute(
            "INSERT INTO users (id, alias, budget_id, profile_id, spend, next_budget_reset_at, created_at) VALUES (?1, ?2, ?3, ?4, 0.0, ?5, ?6)",
            params![user_id, alias, effective_budget, effective_profile, next_reset, created_at],
        )?;
        Ok(UserRecord {
            id: user_id.to_string(),
            alias: alias.map(str::to_string),
            budget_id: effective_budget,
            profile_id: effective_profile,
            spend: 0.0,
            next_budget_reset_at: next_reset,
            created_at,
        })
    }

    pub fn get_user(&self, user_id: &str) -> GatewayResult<Option<UserRecord>> {
        let conn = self.read_conn()?;
        let mut stmt = conn.prepare_cached(
            "SELECT id, alias, budget_id, profile_id, spend, next_budget_reset_at, created_at FROM users WHERE id = ?1",
        )?;
        stmt.query_row(params![user_id], map_user)
            .optional()
            .map_err(Into::into)
    }

    pub fn list_users(&self) -> GatewayResult<Vec<UserRecord>> {
        let conn = self.read_conn()?;
        let mut stmt = conn.prepare_cached(
            "SELECT id, alias, budget_id, profile_id, spend, next_budget_reset_at, created_at FROM users ORDER BY created_at",
        )?;
        let rows = stmt.query_map([], map_user)?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    pub fn update_user(
        &self,
        user_id: &str,
        alias: Option<Option<&str>>,
        profile_id: Option<Option<&str>>,
    ) -> GatewayResult<UserRecord> {
        let conn = self.lock()?;
        if let Some(a) = alias {
            conn.execute(
                "UPDATE users SET alias = ?1 WHERE id = ?2",
                params![a, user_id],
            )?;
        }
        if let Some(p) = profile_id {
            match p {
                None => {
                    conn.execute(
                        "UPDATE users SET profile_id = NULL, budget_id = NULL, next_budget_reset_at = NULL WHERE id = ?1",
                        params![user_id],
                    )?;
                }
                Some(pid) => {
                    let profile = self.load_profile_in_conn(&conn, pid)?.ok_or_else(|| {
                        GatewayError::bad_request(format!("profile {pid} not found"))
                    })?;
                    if !profile.enabled {
                        return Err(GatewayError::bad_request(format!(
                            "profile {pid} is disabled"
                        )));
                    }
                    let next_reset = profile
                        .budget_id
                        .as_deref()
                        .map(|bid| compute_next_reset(&conn, bid))
                        .transpose()?;
                    conn.execute(
                        "UPDATE users SET profile_id = ?1, budget_id = ?2, next_budget_reset_at = ?3 WHERE id = ?4",
                        params![pid, profile.budget_id, next_reset, user_id],
                    )?;
                }
            }
        }
        conn.query_row(
            "SELECT id, alias, budget_id, profile_id, spend, next_budget_reset_at, created_at FROM users WHERE id = ?1",
            params![user_id],
            map_user,
        )
        .optional()?
        .ok_or_else(|| GatewayError::not_found(format!("user {user_id} not found")))
    }

    /// Delete a user and all of their API keys.
    pub fn delete_user(&self, user_id: &str) -> GatewayResult<u32> {
        let conn = self.lock()?;
        let tx = conn.unchecked_transaction()?;
        let keys_deleted =
            tx.execute("DELETE FROM api_keys WHERE user_id = ?1", params![user_id])? as u32;
        let users_deleted = tx.execute("DELETE FROM users WHERE id = ?1", params![user_id])?;
        if users_deleted == 0 {
            return Err(GatewayError::not_found(format!("user {user_id} not found")));
        }
        tx.commit()?;
        Ok(keys_deleted)
    }

    pub fn user_exists(&self, user_id: &str) -> GatewayResult<bool> {
        let conn = self.read_conn()?;
        let mut stmt = conn.prepare_cached("SELECT 1 FROM users WHERE id = ?1 LIMIT 1")?;
        Ok(stmt
            .query_row(params![user_id], |_| Ok(()))
            .optional()?
            .is_some())
    }

    pub fn create_profile(&self, params: CreateProfileParams<'_>) -> GatewayResult<ProfileRecord> {
        let CreateProfileParams {
            name,
            description,
            allowed_models,
            routes,
            budget_id,
            max_reasoning_effort,
            enabled,
        } = params;
        let name = name.trim();
        if name.is_empty() {
            return Err(GatewayError::bad_request("name is required"));
        }
        let routes = normalize_profile_routes(routes)?;
        ensure_profile_policy(allowed_models, &routes)?;
        if let Some(bid) = budget_id
            && self.get_budget(bid)?.is_none()
        {
            return Err(GatewayError::bad_request(format!(
                "budget {bid} does not exist"
            )));
        }
        let id = Uuid::new_v4().to_string();
        let created_at = chrono::Utc::now().to_rfc3339();
        let conn = self.lock()?;
        let tx = conn.unchecked_transaction()?;
        tx.execute(
            "INSERT INTO profiles (id, name, description, budget_id, max_reasoning_effort, enabled, created_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                id,
                name,
                description,
                budget_id,
                max_reasoning_effort,
                i32::from(enabled),
                created_at
            ],
        )?;
        for pattern in allowed_models {
            tx.execute(
                "INSERT INTO profile_models (profile_id, model_pattern) VALUES (?1, ?2)",
                params![id, pattern],
            )?;
        }
        write_profile_routes(&tx, &id, &routes)?;
        tx.commit()?;
        drop(conn);
        self.get_profile(&id)?
            .ok_or_else(|| GatewayError::Internal("profile missing after create".into()))
    }

    pub fn get_profile(&self, profile_id: &str) -> GatewayResult<Option<ProfileRecord>> {
        let conn = self.read_conn()?;
        self.load_profile_in_conn(&conn, profile_id)
    }

    pub fn list_profiles(&self) -> GatewayResult<Vec<ProfileRecord>> {
        let conn = self.read_conn()?;
        let mut models_by_profile: HashMap<String, Vec<String>> = HashMap::new();
        {
            let mut stmt = conn.prepare_cached(
                "SELECT profile_id, model_pattern FROM profile_models ORDER BY profile_id, model_pattern",
            )?;
            let rows = stmt.query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })?;
            for row in rows {
                let (pid, pat) = row?;
                models_by_profile.entry(pid).or_default().push(pat);
            }
        }
        let mut routes_by_profile: HashMap<String, Vec<ProfileRouteStep>> = HashMap::new();
        {
            let mut stmt = conn.prepare_cached(
                "SELECT profile_id, model, until_usd, reasoning_effort FROM profile_routes ORDER BY profile_id, position",
            )?;
            let rows = stmt.query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    ProfileRouteStep {
                        model: row.get(1)?,
                        until_usd: row.get(2)?,
                        reasoning_effort: row.get(3)?,
                    },
                ))
            })?;
            for row in rows {
                let (pid, step) = row?;
                routes_by_profile.entry(pid).or_default().push(step);
            }
        }
        let mut user_counts: HashMap<String, u32> = HashMap::new();
        {
            let mut stmt = conn.prepare_cached(
                "SELECT profile_id, COUNT(*) FROM users WHERE profile_id IS NOT NULL GROUP BY profile_id",
            )?;
            let rows = stmt.query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)? as u32))
            })?;
            for row in rows {
                let (pid, count) = row?;
                user_counts.insert(pid, count);
            }
        }
        let mut stmt = conn.prepare_cached(
            "SELECT id, name, description, budget_id, max_reasoning_effort, enabled, created_at FROM profiles ORDER BY created_at",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, Option<String>>(2)?,
                row.get::<_, Option<String>>(3)?,
                row.get::<_, Option<String>>(4)?,
                row.get::<_, i32>(5)? != 0,
                row.get::<_, String>(6)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (id, name, description, budget_id, max_reasoning_effort, enabled, created_at) =
                row?;
            let allowed_models = models_by_profile.remove(&id).unwrap_or_default();
            let routes = routes_by_profile.remove(&id).unwrap_or_default();
            let user_count = user_counts.get(&id).copied().unwrap_or(0);
            out.push(ProfileRecord {
                id,
                name,
                description,
                budget_id,
                max_reasoning_effort,
                enabled,
                allowed_models,
                routes,
                user_count,
                created_at,
            });
        }
        Ok(out)
    }

    pub fn update_profile(&self, params: UpdateProfileParams<'_>) -> GatewayResult<ProfileRecord> {
        let UpdateProfileParams {
            profile_id,
            name,
            description,
            allowed_models,
            routes,
            budget_id,
            max_reasoning_effort,
            enabled,
        } = params;
        if let Some(Some(bid)) = budget_id
            && self.get_budget(bid)?.is_none()
        {
            return Err(GatewayError::bad_request(format!(
                "budget {bid} does not exist"
            )));
        }
        let existing = self
            .get_profile(profile_id)?
            .ok_or_else(|| GatewayError::not_found(format!("profile {profile_id} not found")))?;
        let next_models = allowed_models
            .map(<[String]>::to_vec)
            .unwrap_or(existing.allowed_models);
        let next_routes = match routes {
            Some(steps) => normalize_profile_routes(steps)?,
            None => existing.routes,
        };
        ensure_profile_policy(&next_models, &next_routes)?;
        let conn = self.lock()?;
        let tx = conn.unchecked_transaction()?;
        if let Some(n) = name {
            let n = n.trim();
            if n.is_empty() {
                return Err(GatewayError::bad_request("name is required"));
            }
            tx.execute(
                "UPDATE profiles SET name = ?1 WHERE id = ?2",
                params![n, profile_id],
            )?;
        }
        if let Some(d) = description {
            tx.execute(
                "UPDATE profiles SET description = ?1 WHERE id = ?2",
                params![d, profile_id],
            )?;
        }
        if let Some(e) = enabled {
            tx.execute(
                "UPDATE profiles SET enabled = ?1 WHERE id = ?2",
                params![i32::from(e), profile_id],
            )?;
        }
        if let Some(effort) = max_reasoning_effort {
            tx.execute(
                "UPDATE profiles SET max_reasoning_effort = ?1 WHERE id = ?2",
                params![effort, profile_id],
            )?;
        }
        if let Some(b) = budget_id {
            tx.execute(
                "UPDATE profiles SET budget_id = ?1 WHERE id = ?2",
                params![b, profile_id],
            )?;
            let next_reset = b.map(|bid| compute_next_reset_tx(&tx, bid)).transpose()?;
            tx.execute(
                "UPDATE users SET budget_id = ?1, next_budget_reset_at = ?2 WHERE profile_id = ?3",
                params![b, next_reset, profile_id],
            )?;
        }
        if let Some(models) = allowed_models {
            tx.execute(
                "DELETE FROM profile_models WHERE profile_id = ?1",
                params![profile_id],
            )?;
            for pattern in models {
                tx.execute(
                    "INSERT INTO profile_models (profile_id, model_pattern) VALUES (?1, ?2)",
                    params![profile_id, pattern],
                )?;
            }
        }
        if let Some(steps) = routes {
            let steps = normalize_profile_routes(steps)?;
            write_profile_routes(&tx, profile_id, &steps)?;
        }
        tx.commit()?;
        drop(conn);
        self.get_profile(profile_id)?
            .ok_or_else(|| GatewayError::not_found(format!("profile {profile_id} not found")))
    }

    pub fn delete_profile(&self, profile_id: &str) -> GatewayResult<u32> {
        let conn = self.lock()?;
        let tx = conn.unchecked_transaction()?;
        let users_cleared = tx.execute(
            "UPDATE users SET profile_id = NULL, budget_id = NULL, next_budget_reset_at = NULL WHERE profile_id = ?1",
            params![profile_id],
        )? as u32;
        let deleted = tx.execute("DELETE FROM profiles WHERE id = ?1", params![profile_id])?;
        if deleted == 0 {
            return Err(GatewayError::not_found(format!(
                "profile {profile_id} not found"
            )));
        }
        tx.commit()?;
        Ok(users_cleared)
    }

    /// Enabled profile for a user, if assigned.
    pub fn enabled_profile_for_user(&self, user_id: &str) -> GatewayResult<Option<ProfileRecord>> {
        let conn = self.read_conn()?;
        let mut stmt = conn.prepare_cached("SELECT profile_id FROM users WHERE id = ?1")?;
        let profile_id: Option<String> = stmt
            .query_row(params![user_id], |row| row.get(0))
            .optional()?
            .flatten();
        let Some(pid) = profile_id else {
            return Ok(None);
        };
        let profile = self.load_profile_in_conn(&conn, &pid)?;
        Ok(profile.filter(|p| p.enabled))
    }

    fn load_profile_in_conn(
        &self,
        conn: &Connection,
        profile_id: &str,
    ) -> GatewayResult<Option<ProfileRecord>> {
        let mut stmt = conn.prepare_cached(
            "SELECT id, name, description, budget_id, max_reasoning_effort, enabled, created_at FROM profiles WHERE id = ?1",
        )?;
        let Some((id, name, description, budget_id, max_reasoning_effort, enabled, created_at)) =
            stmt.query_row(params![profile_id], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, Option<String>>(2)?,
                    row.get::<_, Option<String>>(3)?,
                    row.get::<_, Option<String>>(4)?,
                    row.get::<_, i32>(5)? != 0,
                    row.get::<_, String>(6)?,
                ))
            })
            .optional()?
        else {
            return Ok(None);
        };
        let allowed_models = self.list_profile_models_in_conn(conn, &id)?;
        let routes = self.list_profile_routes_in_conn(conn, &id)?;
        let user_count = self.count_profile_users_in_conn(conn, &id)?;
        Ok(Some(ProfileRecord {
            id,
            name,
            description,
            budget_id,
            max_reasoning_effort,
            enabled,
            allowed_models,
            routes,
            user_count,
            created_at,
        }))
    }

    /// Active Chat and Responses step for a user on a routed profile.
    ///
    /// `Ok(None)` means the user has no enabled route. Spend past the last cap
    /// is [`GatewayError::route_exhausted`].
    pub fn active_chat_route(&self, user_id: &str) -> GatewayResult<Option<ActiveChatRoute>> {
        let (routes, max_reasoning_effort, budget_id, spend, next_reset) = {
            let conn = self.read_conn()?;
            let mut u_stmt = conn.prepare_cached(
                "SELECT profile_id, budget_id, spend, next_budget_reset_at FROM users WHERE id = ?1",
            )?;
            let Some((profile_id, budget_id, spend, next_reset)) = u_stmt
                .query_row(params![user_id], |row| {
                    Ok((
                        row.get::<_, Option<String>>(0)?,
                        row.get::<_, Option<String>>(1)?,
                        row.get::<_, f64>(2)?,
                        row.get::<_, Option<String>>(3)?,
                    ))
                })
                .optional()?
            else {
                return Ok(None);
            };
            let Some(pid) = profile_id else {
                return Ok(None);
            };
            let mut p_stmt = conn.prepare_cached(
                "SELECT enabled, max_reasoning_effort FROM profiles WHERE id = ?1",
            )?;
            let Some((enabled, max_reasoning_effort)) = p_stmt
                .query_row(params![pid], |row| {
                    Ok((row.get::<_, i32>(0)? != 0, row.get::<_, Option<String>>(1)?))
                })
                .optional()?
            else {
                return Ok(None);
            };
            if !enabled {
                return Ok(None);
            }
            let routes = self.list_profile_routes_in_conn(&conn, &pid)?;
            if routes.is_empty() {
                return Ok(None);
            }
            (routes, max_reasoning_effort, budget_id, spend, next_reset)
        };

        let spend = if budget_id.is_some() {
            let now_rfc = chrono::Utc::now().to_rfc3339();
            let reset_due = next_reset
                .as_deref()
                .is_none_or(|reset_at| reset_at <= now_rfc.as_str());
            if reset_due {
                self.prepare_user_budget(user_id)?.2
            } else {
                spend
            }
        } else {
            spend
        };
        let step = select_route_step(&routes, spend)?;
        Ok(Some(ActiveChatRoute {
            model: step.model.clone(),
            reasoning_effort: step.reasoning_effort.clone(),
            max_reasoning_effort,
        }))
    }

    /// Exact route models for `GET /v1/models` when the user has a route.
    pub fn route_models_for_user(&self, user_id: &str) -> GatewayResult<Option<Vec<String>>> {
        let conn = self.read_conn()?;
        let mut u_stmt = conn.prepare_cached("SELECT profile_id FROM users WHERE id = ?1")?;
        let Some(pid) = u_stmt
            .query_row(params![user_id], |row| row.get::<_, Option<String>>(0))
            .optional()?
            .flatten()
        else {
            return Ok(None);
        };
        let mut p_stmt = conn.prepare_cached("SELECT enabled FROM profiles WHERE id = ?1")?;
        let enabled = p_stmt
            .query_row(params![pid], |row| Ok(row.get::<_, i32>(0)? != 0))
            .optional()?
            .unwrap_or(false);
        if !enabled {
            return Ok(None);
        }
        let routes = self.list_profile_routes_in_conn(&conn, &pid)?;
        if routes.is_empty() {
            return Ok(None);
        }
        Ok(Some(routes.into_iter().map(|step| step.model).collect()))
    }

    fn list_profile_routes_in_conn(
        &self,
        conn: &Connection,
        profile_id: &str,
    ) -> GatewayResult<Vec<ProfileRouteStep>> {
        let mut stmt = conn.prepare_cached(
            "SELECT model, until_usd, reasoning_effort FROM profile_routes WHERE profile_id = ?1 ORDER BY position",
        )?;
        let rows = stmt.query_map(params![profile_id], |row| {
            Ok(ProfileRouteStep {
                model: row.get(0)?,
                until_usd: row.get(1)?,
                reasoning_effort: row.get(2)?,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    fn list_profile_models_in_conn(
        &self,
        conn: &Connection,
        profile_id: &str,
    ) -> GatewayResult<Vec<String>> {
        let mut stmt = conn.prepare_cached(
            "SELECT model_pattern FROM profile_models WHERE profile_id = ?1 ORDER BY model_pattern",
        )?;
        let rows = stmt.query_map(params![profile_id], |row| row.get(0))?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    fn count_profile_users_in_conn(
        &self,
        conn: &Connection,
        profile_id: &str,
    ) -> GatewayResult<u32> {
        let mut stmt = conn.prepare_cached("SELECT COUNT(*) FROM users WHERE profile_id = ?1")?;
        let count: i64 = stmt.query_row(params![profile_id], |row| row.get(0))?;
        Ok(count as u32)
    }

    pub fn create_api_key(
        &self,
        name: Option<&str>,
        user_id: &str,
        allowed_models: &[String],
        expires_at: Option<&str>,
        metadata_json: Option<&str>,
    ) -> GatewayResult<CreateKeyResult> {
        if !self.user_exists(user_id)? {
            return Err(GatewayError::bad_request(format!(
                "user {user_id} does not exist"
            )));
        }
        if allowed_models.is_empty() {
            let routed = self
                .enabled_profile_for_user(user_id)?
                .is_some_and(|profile| !profile.routes.is_empty());
            if !routed {
                return Err(GatewayError::bad_request(
                    "allowed_models must contain at least one pattern",
                ));
            }
        }

        let plaintext = format!("sgw-{}", Uuid::new_v4().simple());
        let key_hash = hash_key(&plaintext);
        let key_prefix = plaintext.chars().take(12).collect::<String>() + "...";
        let id = Uuid::new_v4().to_string();
        let created_at = chrono::Utc::now().to_rfc3339();

        let conn = self.lock()?;
        let tx = conn.unchecked_transaction()?;
        tx.execute(
            "INSERT INTO api_keys (id, key_hash, key_prefix, name, user_id, active, expires_at, metadata_json, created_at) VALUES (?1, ?2, ?3, ?4, ?5, 1, ?6, ?7, ?8)",
            params![id, key_hash.as_slice(), key_prefix, name, user_id, expires_at, metadata_json, created_at],
        )?;
        for pattern in allowed_models {
            tx.execute(
                "INSERT INTO api_key_models (key_id, model_pattern) VALUES (?1, ?2)",
                params![id, pattern],
            )?;
        }
        tx.commit()?;

        Ok(CreateKeyResult {
            id,
            plaintext_key: plaintext,
            key_prefix,
        })
    }

    pub fn list_api_keys(&self) -> GatewayResult<Vec<ApiKeyListItem>> {
        let conn = self.read_conn()?;
        let mut models_by_key: HashMap<String, Vec<String>> = HashMap::new();
        {
            let mut m_stmt = conn.prepare_cached(
                "SELECT key_id, model_pattern FROM api_key_models ORDER BY key_id, model_pattern",
            )?;
            let m_rows = m_stmt.query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })?;
            for row in m_rows {
                let (kid, pat) = row?;
                models_by_key.entry(kid).or_default().push(pat);
            }
        }
        let mut stmt = conn.prepare_cached(
            "SELECT id, key_prefix, name, user_id, active, expires_at, metadata_json, created_at FROM api_keys ORDER BY created_at",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, Option<String>>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, i32>(4)? != 0,
                row.get::<_, Option<String>>(5)?,
                row.get::<_, Option<String>>(6)?,
                row.get::<_, String>(7)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (id, key_prefix, name, user_id, active, expires_at, metadata_json, created_at) =
                row?;
            let models = models_by_key.remove(&id).unwrap_or_default();
            out.push(ApiKeyListItem {
                id,
                key_prefix,
                name,
                user_id,
                active,
                expires_at,
                metadata_json,
                allowed_models: models,
                created_at,
            });
        }
        Ok(out)
    }

    pub fn lookup_api_key_by_hash(&self, hash: &[u8; 32]) -> GatewayResult<Option<ApiKeyRecord>> {
        let conn = self.read_conn()?;
        let mut stmt = conn.prepare_cached(
            "SELECT id, key_prefix, name, user_id, active, expires_at, metadata_json, created_at FROM api_keys WHERE key_hash = ?1",
        )?;
        stmt.query_row(params![hash.as_slice()], map_api_key)
            .optional()
            .map_err(Into::into)
    }

    /// Look up a virtual key and its model allowlist while holding one connection lock.
    pub fn lookup_api_key_with_models(
        &self,
        hash: &[u8; 32],
    ) -> GatewayResult<Option<(ApiKeyRecord, Vec<String>)>> {
        let conn = self.read_conn()?;
        let mut stmt = conn.prepare_cached(
            "SELECT id, key_prefix, name, user_id, active, expires_at, metadata_json, created_at FROM api_keys WHERE key_hash = ?1",
        )?;
        let Some(record) = stmt
            .query_row(params![hash.as_slice()], map_api_key)
            .optional()?
        else {
            return Ok(None);
        };
        let models = self.list_key_models_in_conn(&conn, &record.id)?;
        Ok(Some((record, models)))
    }

    pub fn list_key_models(&self, key_id: &str) -> GatewayResult<Vec<String>> {
        let conn = self.read_conn()?;
        self.list_key_models_in_conn(&conn, key_id)
    }

    fn list_key_models_in_conn(
        &self,
        conn: &Connection,
        key_id: &str,
    ) -> GatewayResult<Vec<String>> {
        let mut stmt = conn.prepare_cached(
            "SELECT model_pattern FROM api_key_models WHERE key_id = ?1 ORDER BY model_pattern",
        )?;
        let rows = stmt.query_map(params![key_id], |row| row.get(0))?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    pub fn update_api_key(
        &self,
        key_id: &str,
        active: Option<bool>,
        allowed_models: Option<&[String]>,
        expires_at: Option<Option<&str>>,
        metadata: Option<Option<serde_json::Value>>,
    ) -> GatewayResult<ApiKeyListItem> {
        let conn = self.lock()?;
        let exists = conn
            .query_row(
                "SELECT 1 FROM api_keys WHERE id = ?1",
                params![key_id],
                |_| Ok(()),
            )
            .optional()?
            .is_some();
        if !exists {
            return Err(GatewayError::not_found(format!("key {key_id} not found")));
        }
        let tx = conn.unchecked_transaction()?;
        if let Some(a) = active {
            tx.execute(
                "UPDATE api_keys SET active = ?1 WHERE id = ?2",
                params![i32::from(a), key_id],
            )?;
        }
        if let Some(exp) = expires_at {
            tx.execute(
                "UPDATE api_keys SET expires_at = ?1 WHERE id = ?2",
                params![exp, key_id],
            )?;
        }
        if let Some(meta) = metadata {
            let json = match meta {
                None => None,
                Some(value) => {
                    let existing: Option<String> = tx.query_row(
                        "SELECT metadata_json FROM api_keys WHERE id = ?1",
                        params![key_id],
                        |row| row.get::<_, Option<String>>(0),
                    )?;
                    let merged = merge_metadata_json(existing.as_deref(), &value);
                    Some(
                        serde_json::to_string(&merged)
                            .map_err(|e| GatewayError::bad_request(e.to_string()))?,
                    )
                }
            };
            tx.execute(
                "UPDATE api_keys SET metadata_json = ?1 WHERE id = ?2",
                params![json, key_id],
            )?;
        }
        if let Some(models) = allowed_models {
            if models.is_empty() {
                return Err(GatewayError::bad_request(
                    "allowed_models must contain at least one pattern",
                ));
            }
            tx.execute(
                "DELETE FROM api_key_models WHERE key_id = ?1",
                params![key_id],
            )?;
            for pattern in models {
                tx.execute(
                    "INSERT INTO api_key_models (key_id, model_pattern) VALUES (?1, ?2)",
                    params![key_id, pattern],
                )?;
            }
        }
        tx.commit()?;
        let mut stmt = conn.prepare_cached(
            "SELECT id, key_prefix, name, user_id, active, expires_at, metadata_json, created_at FROM api_keys WHERE id = ?1",
        )?;
        let record = stmt
            .query_row(params![key_id], map_api_key)
            .optional()?
            .ok_or_else(|| GatewayError::not_found(format!("key {key_id} not found")))?;
        let allowed_models = self.list_key_models_in_conn(&conn, key_id)?;
        Ok(ApiKeyListItem {
            id: record.id,
            key_prefix: record.key_prefix,
            name: record.name,
            user_id: record.user_id,
            active: record.active != 0,
            expires_at: record.expires_at,
            metadata_json: record.metadata_json,
            allowed_models,
            created_at: record.created_at,
        })
    }

    pub fn delete_api_key(&self, key_id: &str) -> GatewayResult<()> {
        let conn = self.lock()?;
        let n = conn.execute("DELETE FROM api_keys WHERE id = ?1", params![key_id])?;
        if n == 0 {
            return Err(GatewayError::not_found(format!("key {key_id} not found")));
        }
        Ok(())
    }

    pub fn get_budget(&self, budget_id: &str) -> GatewayResult<Option<BudgetRecord>> {
        let conn = self.read_conn()?;
        let mut stmt = conn.prepare_cached(
            "SELECT id, max_budget, duration_sec, enforce, created_at FROM budgets WHERE id = ?1",
        )?;
        stmt.query_row(params![budget_id], map_budget)
            .optional()
            .map_err(Into::into)
    }

    /// Lazy budget reset + pre-request enforce check. Returns `(enforce, max_budget, current_spend)`.
    ///
    /// The common path is a `SELECT` only on the read pool. A write transaction runs
    /// only when the reset window is missing (first setup) or already past.
    pub fn prepare_user_budget(&self, user_id: &str) -> GatewayResult<(bool, f64, f64)> {
        {
            let conn = self.read_conn()?;
            let mut u_stmt = conn.prepare_cached(
                "SELECT budget_id, spend, next_budget_reset_at FROM users WHERE id = ?1",
            )?;
            let (budget_id, spend, next_reset) = u_stmt
                .query_row(params![user_id], |row| {
                    Ok((
                        row.get::<_, Option<String>>(0)?,
                        row.get::<_, f64>(1)?,
                        row.get::<_, Option<String>>(2)?,
                    ))
                })
                .map_err(|_| GatewayError::not_found(format!("user {user_id} not found")))?;

            let Some(budget_id) = budget_id else {
                return Ok((false, f64::MAX, spend));
            };

            let mut b_stmt = conn.prepare_cached(
                "SELECT max_budget, duration_sec, enforce FROM budgets WHERE id = ?1",
            )?;
            let (max_budget, _duration_sec, enforce) = b_stmt
                .query_row(params![budget_id], |row| {
                    Ok((
                        row.get::<_, f64>(0)?,
                        row.get::<_, i64>(1)?,
                        row.get::<_, i32>(2)? != 0,
                    ))
                })
                .map_err(|_| GatewayError::not_found(format!("budget {budget_id} not found")))?;

            let now_rfc = chrono::Utc::now().to_rfc3339();
            let reset_due = next_reset
                .as_deref()
                .is_none_or(|reset_at| reset_at <= now_rfc.as_str());
            if !reset_due {
                return Ok((enforce, max_budget, spend));
            }
        }

        let conn = self.lock()?;
        let (budget_id, spend, next_reset) = conn
            .prepare_cached(
                "SELECT budget_id, spend, next_budget_reset_at FROM users WHERE id = ?1",
            )?
            .query_row(params![user_id], |row| {
                Ok((
                    row.get::<_, Option<String>>(0)?,
                    row.get::<_, f64>(1)?,
                    row.get::<_, Option<String>>(2)?,
                ))
            })
            .map_err(|_| GatewayError::not_found(format!("user {user_id} not found")))?;

        let Some(budget_id) = budget_id else {
            return Ok((false, f64::MAX, spend));
        };

        let (max_budget, duration_sec, enforce) = conn
            .prepare_cached("SELECT max_budget, duration_sec, enforce FROM budgets WHERE id = ?1")?
            .query_row(params![budget_id], |row| {
                Ok((
                    row.get::<_, f64>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, i32>(2)? != 0,
                ))
            })
            .map_err(|_| GatewayError::not_found(format!("budget {budget_id} not found")))?;

        let now = chrono::Utc::now();
        let now_rfc = now.to_rfc3339();
        let reset_due = next_reset
            .as_deref()
            .is_none_or(|reset_at| reset_at <= now_rfc.as_str());
        if !reset_due {
            return Ok((enforce, max_budget, spend));
        }

        let tx = conn.unchecked_transaction()?;
        let mut current_spend = spend;
        if let Some(reset_at) = next_reset {
            if reset_at <= now_rfc {
                let reset_id = Uuid::new_v4().to_string();
                tx.execute(
                    "INSERT INTO budget_reset_logs (id, user_id, budget_id, previous_spend, reset_at) VALUES (?1, ?2, ?3, ?4, ?5)",
                    params![reset_id, user_id, budget_id, spend, now_rfc],
                )?;
                current_spend = 0.0;
                let next = (now + chrono::Duration::seconds(duration_sec)).to_rfc3339();
                tx.execute(
                    "UPDATE users SET spend = 0.0, next_budget_reset_at = ?1 WHERE id = ?2",
                    params![next, user_id],
                )?;
            }
        } else {
            let next = (now + chrono::Duration::seconds(duration_sec)).to_rfc3339();
            tx.execute(
                "UPDATE users SET next_budget_reset_at = ?1 WHERE id = ?2",
                params![next, user_id],
            )?;
        }

        tx.commit()?;
        Ok((enforce, max_budget, current_spend))
    }

    /// Hold `estimate_usd` against the user's budget.
    ///
    /// The reset of an expired window and the hold commit together.
    /// A non-positive or non-finite estimate does not insert a row.
    pub fn reserve_budget(
        &self,
        user_id: &str,
        request_id: &str,
        estimate_usd: f64,
    ) -> GatewayResult<()> {
        self.reserve_budget_with_held(user_id, request_id, estimate_usd)
            .map(|_| ())
    }

    /// Hold `estimate_usd` against the user's budget and report whether a reservation row was inserted.
    pub(crate) fn reserve_budget_with_held(
        &self,
        user_id: &str,
        request_id: &str,
        estimate_usd: f64,
    ) -> GatewayResult<bool> {
        let estimate = finite_nonnegative(estimate_usd);
        if estimate == 0.0 {
            let conn = self.read_conn()?;
            let (budget_id, spend, next_reset, reserved) = conn
                .prepare_cached(
                    "SELECT budget_id, spend, next_budget_reset_at, reserved_usd FROM users WHERE id = ?1",
                )?
                .query_row(params![user_id], |row| {
                    Ok((
                        row.get::<_, Option<String>>(0)?,
                        row.get::<_, f64>(1)?,
                        row.get::<_, Option<String>>(2)?,
                        row.get::<_, f64>(3)?,
                    ))
                })
                .map_err(|_| GatewayError::not_found(format!("user {user_id} not found")))?;
            let Some(budget_id) = budget_id else {
                return Ok(false);
            };
            let (max_budget, _duration_sec, enforce) = conn
                .prepare_cached(
                    "SELECT max_budget, duration_sec, enforce FROM budgets WHERE id = ?1",
                )?
                .query_row(params![budget_id], |row| {
                    Ok((
                        row.get::<_, f64>(0)?,
                        row.get::<_, i64>(1)?,
                        row.get::<_, i32>(2)? != 0,
                    ))
                })
                .map_err(|_| GatewayError::not_found(format!("budget {budget_id} not found")))?;
            let now_rfc = chrono::Utc::now().to_rfc3339();
            let reset_due = next_reset
                .as_deref()
                .is_none_or(|reset_at| reset_at <= now_rfc.as_str());
            if !reset_due && reserved == 0.0 && (!enforce || spend < max_budget) {
                return Ok(false);
            }
        }
        let conn = self.lock()?;
        let tx = conn.unchecked_transaction()?;
        let now = chrono::Utc::now();
        expire_reservations(&tx, now)?;
        let (enforce, max_budget, spend, reserved) =
            budget_snapshot_for_reserve(&tx, user_id, now)?;
        let projected = spend + reserved;
        if enforce && (projected >= max_budget || projected + estimate > max_budget) {
            return Err(GatewayError::budget_exceeded(format!(
                "user {user_id} has exceeded budget (${projected:.4} + ${estimate:.4} > ${max_budget:.4})"
            )));
        }
        let held = enforce && estimate > 0.0;
        if held {
            tx.execute(
                "INSERT INTO budget_reservations (request_id, user_id, amount, created_at) VALUES (?1, ?2, ?3, ?4)",
                params![request_id, user_id, estimate, now.to_rfc3339()],
            )?;
            tx.execute(
                "UPDATE users SET reserved_usd = reserved_usd + ?1 WHERE id = ?2",
                params![estimate, user_id],
            )?;
        }
        tx.commit()?;
        Ok(held)
    }

    /// Drop a hold. A missing row is a successful no-op.
    pub fn release_budget(&self, request_id: &str) -> GatewayResult<()> {
        let conn = self.lock()?;
        let tx = conn.unchecked_transaction()?;
        release_reservation(&tx, request_id)?;
        tx.commit()?;
        Ok(())
    }

    #[cfg(test)]
    fn set_reservation_created_at(&self, request_id: &str, created_at: &str) -> GatewayResult<()> {
        let conn = self.lock()?;
        conn.execute(
            "UPDATE budget_reservations SET created_at = ?1 WHERE request_id = ?2",
            params![created_at, request_id],
        )?;
        Ok(())
    }

    #[cfg(test)]
    fn user_reserved_usd(&self, user_id: &str) -> GatewayResult<f64> {
        let conn = self.lock()?;
        conn.query_row(
            "SELECT reserved_usd FROM users WHERE id = ?1",
            params![user_id],
            |row| row.get(0),
        )
        .map_err(|_| GatewayError::not_found(format!("user {user_id} not found")))
    }

    /// Atomically record usage and increment user spend.
    ///
    /// When a reservation exists for `request_id`, the hold is replaced by `cost_usd`.
    /// A second call for the same request id adds spend again only when the hold is already gone.
    pub fn record_usage(&self, params: RecordUsageParams<'_>) -> GatewayResult<()> {
        let RecordUsageParams {
            key_id,
            user_id,
            model,
            prompt_tokens,
            completion_tokens,
            cost_usd,
            request_id,
        } = params;
        let cost_usd = finite_nonnegative(cost_usd);
        let conn = self.lock()?;
        let tx = conn.unchecked_transaction()?;
        insert_usage_tx(
            &tx,
            RecordUsageParams {
                key_id,
                user_id,
                model,
                prompt_tokens,
                completion_tokens,
                cost_usd,
                request_id,
            },
        )?;
        let held = release_reservation(&tx, request_id)?;
        let spend_user = held
            .as_ref()
            .map(|(user, _)| user.as_str())
            .unwrap_or(user_id);
        tx.execute(
            "UPDATE users SET spend = spend + ?1 WHERE id = ?2",
            params![cost_usd, spend_user],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn list_usage(
        &self,
        user_id: Option<&str>,
        key_id: Option<&str>,
        limit: u32,
    ) -> GatewayResult<Vec<UsageRecord>> {
        let conn = self.read_conn()?;
        let limit = limit.clamp(1, 1000);
        let mut sql = String::from(
            "SELECT id, key_id, user_id, model, prompt_tokens, completion_tokens, cost_usd, request_id, created_at FROM usage_logs WHERE 1=1",
        );
        let mut param_values: Vec<Box<dyn rusqlite::types::ToSql>> = Vec::new();
        if let Some(uid) = user_id {
            sql.push_str(" AND user_id = ?");
            param_values.push(Box::new(uid.to_string()));
        }
        if let Some(kid) = key_id {
            sql.push_str(" AND key_id = ?");
            param_values.push(Box::new(kid.to_string()));
        }
        sql.push_str(" ORDER BY created_at DESC LIMIT ?");
        param_values.push(Box::new(i64::from(limit)));

        let params_ref: Vec<&dyn rusqlite::types::ToSql> =
            param_values.iter().map(|p| p.as_ref()).collect();
        let mut stmt = conn.prepare_cached(&sql)?;
        let rows = stmt.query_map(params_ref.as_slice(), map_usage)?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    /// Delete usage rows whose stored cost is exactly `$0.00`.
    ///
    /// Those rows are leftover local estimates for models with no price table.
    /// Spend is unchanged because those inserts added `0` to `users.spend`.
    pub fn delete_zero_cost_usage(&self) -> GatewayResult<u64> {
        let conn = self.lock()?;
        let deleted = conn.execute("DELETE FROM usage_logs WHERE cost_usd = 0", [])?;
        Ok(deleted as u64)
    }

    pub fn usage_summary(
        &self,
        user_id: Option<&str>,
        key_id: Option<&str>,
        from: Option<&str>,
        to: Option<&str>,
        group_by: UsageSummaryGroupBy,
    ) -> GatewayResult<UsageSummary> {
        let conn = self.read_conn()?;
        let mut where_sql = String::from(" WHERE 1=1");
        let mut params: Vec<Box<dyn rusqlite::types::ToSql>> = Vec::new();
        if let Some(uid) = user_id {
            where_sql.push_str(" AND user_id = ?");
            params.push(Box::new(uid.to_string()));
        }
        if let Some(kid) = key_id {
            where_sql.push_str(" AND key_id = ?");
            params.push(Box::new(kid.to_string()));
        }
        if let Some(from) = from {
            where_sql.push_str(" AND created_at >= ?");
            params.push(Box::new(from.to_string()));
        }
        if let Some(to) = to {
            where_sql.push_str(" AND created_at <= ?");
            params.push(Box::new(to.to_string()));
        }

        let params_ref: Vec<&dyn rusqlite::types::ToSql> =
            params.iter().map(|p| p.as_ref()).collect();
        let group_col = group_by.group_sql();
        let groups_sql = format!(
            "SELECT {group_col}, COUNT(*), COALESCE(SUM(prompt_tokens), 0), COALESCE(SUM(completion_tokens), 0), COALESCE(SUM(cost_usd), 0.0) FROM usage_logs{where_sql} GROUP BY {group_col} ORDER BY SUM(cost_usd) DESC"
        );
        let mut stmt = conn.prepare_cached(&groups_sql)?;
        let rows = stmt.query_map(params_ref.as_slice(), |row| {
            Ok(UsageSummaryRow {
                key: row.get(0)?,
                requests: row.get::<_, i64>(1)? as u64,
                prompt_tokens: row.get::<_, i64>(2)? as u64,
                completion_tokens: row.get::<_, i64>(3)? as u64,
                cost_usd: row.get(4)?,
            })
        })?;
        let groups = rows.collect::<Result<Vec<_>, _>>()?;
        let mut requests = 0u64;
        let mut prompt_tokens = 0u64;
        let mut completion_tokens = 0u64;
        let mut cost_usd = 0.0f64;
        for g in &groups {
            requests += g.requests;
            prompt_tokens += g.prompt_tokens;
            completion_tokens += g.completion_tokens;
            cost_usd += g.cost_usd;
        }

        Ok(UsageSummary {
            totals: UsageSummaryTotals {
                requests,
                prompt_tokens,
                completion_tokens,
                cost_usd,
            },
            groups,
        })
    }

    pub fn list_budget_reset_logs(
        &self,
        user_id: Option<&str>,
        limit: u32,
    ) -> GatewayResult<Vec<BudgetResetLogRecord>> {
        let conn = self.read_conn()?;
        let limit = limit.clamp(1, 1000);
        let mut sql = String::from(
            "SELECT id, user_id, budget_id, previous_spend, reset_at FROM budget_reset_logs WHERE 1=1",
        );
        let mut param_values: Vec<Box<dyn rusqlite::types::ToSql>> = Vec::new();
        if let Some(uid) = user_id {
            sql.push_str(" AND user_id = ?");
            param_values.push(Box::new(uid.to_string()));
        }
        sql.push_str(" ORDER BY reset_at DESC LIMIT ?");
        param_values.push(Box::new(i64::from(limit)));

        let params_ref: Vec<&dyn rusqlite::types::ToSql> =
            param_values.iter().map(|p| p.as_ref()).collect();
        let mut stmt = conn.prepare_cached(&sql)?;
        let rows = stmt.query_map(params_ref.as_slice(), |row| {
            Ok(BudgetResetLogRecord {
                id: row.get(0)?,
                user_id: row.get(1)?,
                budget_id: row.get(2)?,
                previous_spend: row.get(3)?,
                reset_at: row.get(4)?,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    pub fn insert_proxy_provider(
        &self,
        row: NewProxyProvider,
    ) -> GatewayResult<ProxyProviderRecord> {
        let slug = row.slug.clone();
        if self.get_proxy_provider_secret(&slug)?.is_some() {
            return Err(GatewayError::bad_request(format!(
                "proxy provider '{slug}' already exists"
            )));
        }
        let now = chrono::Utc::now().to_rfc3339();
        let conn = self.lock()?;
        conn.execute(
            "INSERT INTO proxy_providers (
                slug, label, base_url, api_key_nonce, api_key_ciphertext, key_suffix, enabled, created_at, updated_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                row.slug,
                row.label,
                row.base_url,
                row.api_key_nonce,
                row.api_key_ciphertext,
                row.key_suffix,
                i32::from(row.enabled),
                now,
                now,
            ],
        )?;
        drop(conn);
        self.get_proxy_provider(&slug)?
            .ok_or_else(|| GatewayError::Internal("proxy provider missing after create".into()))
    }

    pub fn get_proxy_provider(&self, slug: &str) -> GatewayResult<Option<ProxyProviderRecord>> {
        Ok(self
            .get_proxy_provider_secret(slug)?
            .map(|row| row.public_record()))
    }

    pub fn get_proxy_provider_secret(
        &self,
        slug: &str,
    ) -> GatewayResult<Option<ProxyProviderStored>> {
        let conn = self.read_conn()?;
        let mut stmt = conn.prepare_cached(
            "SELECT slug, label, base_url, api_key_nonce, api_key_ciphertext, key_suffix, enabled, created_at, updated_at
             FROM proxy_providers WHERE slug = ?1",
        )?;
        stmt.query_row(params![slug], map_proxy_row)
            .optional()
            .map_err(Into::into)
    }

    pub fn list_proxy_providers(&self) -> GatewayResult<Vec<ProxyProviderRecord>> {
        Ok(self
            .list_proxy_provider_secrets()?
            .into_iter()
            .map(|row| row.public_record())
            .collect())
    }

    pub fn list_proxy_provider_secrets(&self) -> GatewayResult<Vec<ProxyProviderStored>> {
        let conn = self.read_conn()?;
        let mut stmt = conn.prepare_cached(
            "SELECT slug, label, base_url, api_key_nonce, api_key_ciphertext, key_suffix, enabled, created_at, updated_at
             FROM proxy_providers ORDER BY slug",
        )?;
        let rows = stmt.query_map([], map_proxy_row)?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    pub fn update_proxy_provider_row(
        &self,
        row: &ProxyProviderStored,
    ) -> GatewayResult<ProxyProviderRecord> {
        let now = chrono::Utc::now().to_rfc3339();
        let conn = self.lock()?;
        let changed = conn.execute(
            "UPDATE proxy_providers SET
                label = ?2,
                base_url = ?3,
                api_key_nonce = ?4,
                api_key_ciphertext = ?5,
                key_suffix = ?6,
                enabled = ?7,
                updated_at = ?8
             WHERE slug = ?1",
            params![
                row.slug,
                row.label,
                row.base_url,
                row.api_key_nonce,
                row.api_key_ciphertext,
                row.key_suffix,
                i32::from(row.enabled),
                now,
            ],
        )?;
        if changed == 0 {
            return Err(GatewayError::not_found(format!(
                "proxy provider '{}' not found",
                row.slug
            )));
        }
        drop(conn);
        self.get_proxy_provider(&row.slug)?
            .ok_or_else(|| GatewayError::Internal("proxy provider missing after update".into()))
    }

    pub fn delete_proxy_provider(&self, slug: &str) -> GatewayResult<()> {
        let conn = self.lock()?;
        let changed = conn.execute("DELETE FROM proxy_providers WHERE slug = ?1", params![slug])?;
        if changed == 0 {
            return Err(GatewayError::not_found(format!(
                "proxy provider '{slug}' not found"
            )));
        }
        Ok(())
    }
}

fn map_proxy_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<ProxyProviderStored> {
    Ok(ProxyProviderStored {
        slug: row.get(0)?,
        label: row.get(1)?,
        base_url: row.get(2)?,
        api_key_nonce: row.get(3)?,
        api_key_ciphertext: row.get(4)?,
        key_suffix: row.get(5)?,
        enabled: row.get::<_, i32>(6)? != 0,
        created_at: row.get(7)?,
        updated_at: row.get(8)?,
    })
}

fn finite_nonnegative(value: f64) -> f64 {
    if value.is_finite() && value >= 0.0 {
        value
    } else {
        0.0
    }
}

fn expire_reservations(
    tx: &Transaction<'_>,
    now: chrono::DateTime<chrono::Utc>,
) -> GatewayResult<()> {
    let cutoff = (now - chrono::Duration::minutes(RESERVATION_TTL_MINUTES)).to_rfc3339();
    let mut stmt = tx.prepare_cached(
        "SELECT request_id, user_id, amount FROM budget_reservations WHERE created_at <= ?1",
    )?;
    let rows = stmt
        .query_map(params![cutoff], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, f64>(2)?,
            ))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    drop(stmt);
    for (request_id, user_id, amount) in rows {
        tx.prepare_cached(
            "UPDATE users SET reserved_usd = MAX(0.0, reserved_usd - ?1) WHERE id = ?2",
        )?
        .execute(params![amount, user_id])?;
        tx.prepare_cached("DELETE FROM budget_reservations WHERE request_id = ?1")?
            .execute(params![request_id])?;
    }
    Ok(())
}

fn release_reservation(
    tx: &Transaction<'_>,
    request_id: &str,
) -> GatewayResult<Option<(String, f64)>> {
    let row = tx
        .prepare_cached("SELECT user_id, amount FROM budget_reservations WHERE request_id = ?1")?
        .query_row(params![request_id], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, f64>(1)?))
        })
        .optional()?;
    let Some((user_id, amount)) = row else {
        return Ok(None);
    };
    tx.prepare_cached("DELETE FROM budget_reservations WHERE request_id = ?1")?
        .execute(params![request_id])?;
    tx.prepare_cached("UPDATE users SET reserved_usd = MAX(0.0, reserved_usd - ?1) WHERE id = ?2")?
        .execute(params![amount, user_id])?;
    Ok(Some((user_id, amount)))
}

/// Reset an expired window and return `(enforce, max_budget, spend, reserved)`.
fn budget_snapshot_for_reserve(
    tx: &Transaction<'_>,
    user_id: &str,
    now: chrono::DateTime<chrono::Utc>,
) -> GatewayResult<(bool, f64, f64, f64)> {
    let (budget_id, spend, next_reset, reserved) = tx
        .prepare_cached(
            "SELECT budget_id, spend, next_budget_reset_at, reserved_usd FROM users WHERE id = ?1",
        )?
        .query_row(params![user_id], |row| {
            Ok((
                row.get::<_, Option<String>>(0)?,
                row.get::<_, f64>(1)?,
                row.get::<_, Option<String>>(2)?,
                row.get::<_, f64>(3)?,
            ))
        })
        .map_err(|_| GatewayError::not_found(format!("user {user_id} not found")))?;

    let Some(budget_id) = budget_id else {
        return Ok((false, f64::MAX, spend, reserved));
    };

    let (max_budget, duration_sec, enforce) = tx
        .prepare_cached("SELECT max_budget, duration_sec, enforce FROM budgets WHERE id = ?1")?
        .query_row(params![budget_id], |row| {
            Ok((
                row.get::<_, f64>(0)?,
                row.get::<_, i64>(1)?,
                row.get::<_, i32>(2)? != 0,
            ))
        })
        .map_err(|_| GatewayError::not_found(format!("budget {budget_id} not found")))?;

    let now_rfc = now.to_rfc3339();
    let reset_due = next_reset
        .as_deref()
        .is_none_or(|reset_at| reset_at <= now_rfc.as_str());
    if !reset_due {
        return Ok((enforce, max_budget, spend, reserved));
    }

    let mut current_spend = spend;
    if let Some(reset_at) = next_reset {
        if reset_at <= now_rfc {
            let reset_id = Uuid::new_v4().to_string();
            tx.execute(
                "INSERT INTO budget_reset_logs (id, user_id, budget_id, previous_spend, reset_at) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![reset_id, user_id, budget_id, spend, now_rfc],
            )?;
            current_spend = 0.0;
            let next = (now + chrono::Duration::seconds(duration_sec)).to_rfc3339();
            tx.execute(
                "UPDATE users SET spend = 0.0, next_budget_reset_at = ?1 WHERE id = ?2",
                params![next, user_id],
            )?;
        }
    } else {
        let next = (now + chrono::Duration::seconds(duration_sec)).to_rfc3339();
        tx.execute(
            "UPDATE users SET next_budget_reset_at = ?1 WHERE id = ?2",
            params![next, user_id],
        )?;
    }
    Ok((enforce, max_budget, current_spend, reserved))
}

fn run_migrations(conn: &Connection) -> GatewayResult<()> {
    let mut version: i32 = conn.pragma_query_value(None, "user_version", |row| row.get(0))?;
    if version < 1 {
        conn.execute_batch(MIGRATION_V1)?;
        version = 1;
        conn.pragma_update(None, "user_version", version)?;
    }
    if version < 2 {
        conn.execute_batch(MIGRATION_V2)?;
        version = 2;
        conn.pragma_update(None, "user_version", version)?;
    }
    if version < 3 {
        conn.execute_batch(MIGRATION_V3)?;
        version = 3;
        conn.pragma_update(None, "user_version", version)?;
    }
    if version < 4 {
        conn.execute_batch(MIGRATION_V4)?;
        version = 4;
        conn.pragma_update(None, "user_version", version)?;
    }
    if version < 5 {
        conn.execute_batch(MIGRATION_V5)?;
        version = 5;
        conn.pragma_update(None, "user_version", version)?;
    }
    if version < 6 {
        conn.execute_batch(MIGRATION_V6)?;
        version = 6;
        conn.pragma_update(None, "user_version", version)?;
    }
    if version < 7 {
        conn.execute_batch(MIGRATION_V7)?;
        conn.pragma_update(None, "user_version", SCHEMA_VERSION)?;
    }
    Ok(())
}

fn write_profile_routes(
    tx: &Transaction<'_>,
    profile_id: &str,
    routes: &[ProfileRouteStep],
) -> GatewayResult<()> {
    tx.execute(
        "DELETE FROM profile_routes WHERE profile_id = ?1",
        params![profile_id],
    )?;
    for (position, step) in routes.iter().enumerate() {
        tx.execute(
            "INSERT INTO profile_routes (profile_id, position, model, until_usd, reasoning_effort) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![
                profile_id,
                i64::try_from(position).unwrap_or(i64::MAX),
                step.model,
                step.until_usd,
                step.reasoning_effort,
            ],
        )?;
    }
    Ok(())
}

fn merge_metadata_json(existing: Option<&str>, patch: &serde_json::Value) -> serde_json::Value {
    let mut base = existing
        .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
        .unwrap_or_else(|| serde_json::json!({}));
    if let (Some(base_obj), Some(patch_obj)) = (base.as_object_mut(), patch.as_object()) {
        for (k, v) in patch_obj {
            if v.is_null() {
                base_obj.remove(k);
            } else {
                base_obj.insert(k.clone(), v.clone());
            }
        }
        base
    } else {
        patch.clone()
    }
}

fn compute_next_reset(conn: &Connection, budget_id: &str) -> GatewayResult<String> {
    let duration_sec: i64 = conn.query_row(
        "SELECT duration_sec FROM budgets WHERE id = ?1",
        params![budget_id],
        |row| row.get(0),
    )?;
    Ok((chrono::Utc::now() + chrono::Duration::seconds(duration_sec)).to_rfc3339())
}

fn compute_next_reset_tx(tx: &Transaction<'_>, budget_id: &str) -> GatewayResult<String> {
    let duration_sec: i64 = tx.query_row(
        "SELECT duration_sec FROM budgets WHERE id = ?1",
        params![budget_id],
        |row| row.get(0),
    )?;
    Ok((chrono::Utc::now() + chrono::Duration::seconds(duration_sec)).to_rfc3339())
}

fn insert_usage_tx(tx: &Transaction<'_>, usage: RecordUsageParams<'_>) -> GatewayResult<()> {
    let RecordUsageParams {
        key_id,
        user_id,
        model,
        prompt_tokens,
        completion_tokens,
        cost_usd,
        request_id,
    } = usage;
    let id = Uuid::new_v4().to_string();
    let created_at = chrono::Utc::now().to_rfc3339();
    tx.prepare_cached(
        "INSERT INTO usage_logs (id, key_id, user_id, model, prompt_tokens, completion_tokens, cost_usd, request_id, created_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
    )?
    .execute(params![id, key_id, user_id, model, prompt_tokens, completion_tokens, cost_usd, request_id, created_at])?;
    Ok(())
}

fn map_user(row: &rusqlite::Row<'_>) -> rusqlite::Result<UserRecord> {
    Ok(UserRecord {
        id: row.get(0)?,
        alias: row.get(1)?,
        budget_id: row.get(2)?,
        profile_id: row.get(3)?,
        spend: row.get(4)?,
        next_budget_reset_at: row.get(5)?,
        created_at: row.get(6)?,
    })
}

fn validate_profile_models(allowed_models: &[String]) -> GatewayResult<()> {
    if allowed_models.is_empty() {
        return Err(GatewayError::bad_request(
            "allowed_models must contain at least one pattern",
        ));
    }
    if allowed_models.len() > MAX_PROFILE_MODELS {
        return Err(GatewayError::bad_request(format!(
            "allowed_models is limited to {MAX_PROFILE_MODELS} patterns"
        )));
    }
    Ok(())
}

fn ensure_profile_policy(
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

fn normalize_profile_routes(routes: &[ProfileRouteStep]) -> GatewayResult<Vec<ProfileRouteStep>> {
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

/// First step whose cap is still above `spend`. A missing cap is the rest of the window.
pub fn select_route_step(
    routes: &[ProfileRouteStep],
    spend: f64,
) -> GatewayResult<&ProfileRouteStep> {
    for step in routes {
        match step.until_usd {
            None => return Ok(step),
            Some(cap) if spend < cap => return Ok(step),
            Some(_) => {}
        }
    }
    Err(GatewayError::route_exhausted(
        "spend is past the last route step",
    ))
}

fn map_budget(row: &rusqlite::Row<'_>) -> rusqlite::Result<BudgetRecord> {
    Ok(BudgetRecord {
        id: row.get(0)?,
        max_budget: row.get(1)?,
        duration_sec: row.get(2)?,
        enforce: row.get::<_, i32>(3)? != 0,
        created_at: row.get(4)?,
    })
}

fn map_api_key(row: &rusqlite::Row<'_>) -> rusqlite::Result<ApiKeyRecord> {
    Ok(ApiKeyRecord {
        id: row.get(0)?,
        key_prefix: row.get(1)?,
        name: row.get(2)?,
        user_id: row.get(3)?,
        active: row.get(4)?,
        expires_at: row.get(5)?,
        metadata_json: row.get(6)?,
        created_at: row.get(7)?,
    })
}

fn map_usage(row: &rusqlite::Row<'_>) -> rusqlite::Result<UsageRecord> {
    Ok(UsageRecord {
        id: row.get(0)?,
        key_id: row.get(1)?,
        user_id: row.get(2)?,
        model: row.get(3)?,
        prompt_tokens: row.get::<_, i32>(4)? as u32,
        completion_tokens: row.get::<_, i32>(5)? as u32,
        cost_usd: row.get(6)?,
        request_id: row.get(7)?,
        created_at: row.get(8)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::fixture::{Fixture as _, FixtureError as _};

    #[test]
    fn migrations_and_user_key_flow() {
        let dir = tempfile::tempdir().or_fail();
        let path = dir.path().join("test.db");
        let db = Database::open(&path).or_fail();
        db.create_user("user-1", Some("Alice"), None).or_fail();
        let key = db
            .create_api_key(Some("test"), "user-1", &["openai:*".into()], None, None)
            .or_fail();
        assert!(key.plaintext_key.starts_with("sgw-"));
        let auth = hash_key(&key.plaintext_key);
        let found = db.lookup_api_key_by_hash(&auth).or_fail().or_fail();
        assert_eq!(found.user_id, "user-1");
    }

    #[test]
    fn opens_with_concurrent_write_pragmas() {
        let dir = tempfile::tempdir().or_fail();
        let db = Database::open(dir.path().join("test.db")).or_fail();
        let conn = db.lock().or_fail();
        let busy_timeout: i64 = conn
            .pragma_query_value(None, "busy_timeout", |row| row.get(0))
            .or_fail();
        let synchronous: i64 = conn
            .pragma_query_value(None, "synchronous", |row| row.get(0))
            .or_fail();
        let temp_store: i64 = conn
            .pragma_query_value(None, "temp_store", |row| row.get(0))
            .or_fail();
        assert_eq!(busy_timeout, 5_000);
        assert_eq!(synchronous, 1);
        assert_eq!(temp_store, 2);
    }

    #[test]
    fn update_api_key_merges_metadata_when_existing_is_null() {
        let dir = tempfile::tempdir().or_fail();
        let db = Database::open(dir.path().join("test.db")).or_fail();
        db.create_user("user-1", None, None).or_fail();
        let key = db
            .create_api_key(Some("k1"), "user-1", &["openai:*".into()], None, None)
            .or_fail();
        let updated = db
            .update_api_key(
                &key.id,
                None,
                Some(&["openai:*".into(), "anthropic:*".into()]),
                None,
                Some(Some(
                    serde_json::json!({ "max_reasoning_effort": "medium" }),
                )),
            )
            .or_fail();
        assert!(updated.allowed_models.contains(&"openai:*".to_string()));
        assert!(updated.allowed_models.contains(&"anthropic:*".to_string()));
        let meta: serde_json::Value =
            serde_json::from_str(updated.metadata_json.as_deref().or_fail()).or_fail();
        assert_eq!(meta["max_reasoning_effort"], "medium");
    }

    #[test]
    fn delete_user_removes_keys() {
        let dir = tempfile::tempdir().or_fail();
        let path = dir.path().join("test.db");
        let db = Database::open(&path).or_fail();
        db.create_user("user-1", None, None).or_fail();
        db.create_api_key(Some("k1"), "user-1", &["openai:*".into()], None, None)
            .or_fail();
        db.create_api_key(Some("k2"), "user-1", &["anthropic:*".into()], None, None)
            .or_fail();
        assert_eq!(db.delete_user("user-1").or_fail(), 2);
        assert!(!db.user_exists("user-1").or_fail());
        assert!(db.list_api_keys().or_fail().is_empty());
    }

    #[test]
    fn prepare_user_budget_is_read_only_when_reset_is_not_due() {
        let dir = tempfile::tempdir().or_fail();
        let db = Database::open(dir.path().join("test.db")).or_fail();
        let budget = db.create_budget(10.0, 86_400, true).or_fail();
        let profile = db
            .create_profile(CreateProfileParams {
                name: "budgeted",
                description: None,
                allowed_models: &["openai:*".into()],
                routes: &[],
                budget_id: Some(&budget.id),
                max_reasoning_effort: None,
                enabled: true,
            })
            .or_fail();
        db.create_user("user-1", None, Some(&profile.id)).or_fail();
        db.record_usage(RecordUsageParams {
            key_id: None,
            user_id: "user-1",
            model: "openai:gpt-4o-mini",
            prompt_tokens: 10,
            completion_tokens: 5,
            cost_usd: 0.25,
            request_id: "req-1",
        })
        .or_fail();
        let before = db.get_user("user-1").or_fail().or_fail();
        let (enforce, max_budget, spend) = db.prepare_user_budget("user-1").or_fail();
        assert!(enforce);
        assert_eq!(max_budget, 10.0);
        assert_eq!(spend, 0.25);
        let after = db.get_user("user-1").or_fail().or_fail();
        assert_eq!(after.spend, before.spend);
        assert_eq!(after.next_budget_reset_at, before.next_budget_reset_at);
        assert!(
            db.list_budget_reset_logs(Some("user-1"), 10)
                .or_fail()
                .is_empty()
        );
    }

    #[test]
    fn prepare_user_budget_resets_when_window_is_past() {
        let dir = tempfile::tempdir().or_fail();
        let db = Database::open(dir.path().join("test.db")).or_fail();
        let budget = db.create_budget(10.0, 86_400, true).or_fail();
        let profile = db
            .create_profile(CreateProfileParams {
                name: "budgeted",
                description: None,
                allowed_models: &["openai:*".into()],
                routes: &[],
                budget_id: Some(&budget.id),
                max_reasoning_effort: None,
                enabled: true,
            })
            .or_fail();
        db.create_user("user-1", None, Some(&profile.id)).or_fail();
        db.record_usage(RecordUsageParams {
            key_id: None,
            user_id: "user-1",
            model: "openai:gpt-4o-mini",
            prompt_tokens: 10,
            completion_tokens: 5,
            cost_usd: 0.25,
            request_id: "req-1",
        })
        .or_fail();
        {
            let conn = db.lock().or_fail();
            conn.execute(
                "UPDATE users SET next_budget_reset_at = ?1 WHERE id = ?2",
                params!["2000-01-01T00:00:00+00:00", "user-1"],
            )
            .or_fail();
        }
        let (enforce, max_budget, spend) = db.prepare_user_budget("user-1").or_fail();
        assert!(enforce);
        assert_eq!(max_budget, 10.0);
        assert_eq!(spend, 0.0);
        let after = db.get_user("user-1").or_fail().or_fail();
        assert_eq!(after.spend, 0.0);
        assert_ne!(
            after.next_budget_reset_at.as_deref(),
            Some("2000-01-01T00:00:00+00:00")
        );
        assert_eq!(
            db.list_budget_reset_logs(Some("user-1"), 10)
                .or_fail()
                .len(),
            1
        );
    }

    #[test]
    fn profile_assign_sets_user_budget_and_key_can_inherit() {
        let dir = tempfile::tempdir().or_fail();
        let db = Database::open(dir.path().join("test.db")).or_fail();
        let budget = db.create_budget(25.0, 86_400, true).or_fail();
        let profile = db
            .create_profile(CreateProfileParams {
                name: "default",
                description: Some("Default profile"),
                allowed_models: &["openai:*".into(), "anthropic:*".into()],
                routes: &[],
                budget_id: Some(&budget.id),
                max_reasoning_effort: Some("medium"),
                enabled: true,
            })
            .or_fail();
        let user = db
            .create_user("user-1", Some("Alice"), Some(&profile.id))
            .or_fail();
        assert_eq!(user.profile_id.as_deref(), Some(profile.id.as_str()));
        assert_eq!(user.budget_id.as_deref(), Some(budget.id.as_str()));

        let inherited = db.enabled_profile_for_user("user-1").or_fail().or_fail();
        assert_eq!(inherited.allowed_models, profile.allowed_models);
        assert_eq!(inherited.max_reasoning_effort.as_deref(), Some("medium"));

        let budget2 = db.create_budget(50.0, 86_400, true).or_fail();
        db.update_profile(UpdateProfileParams {
            profile_id: &profile.id,
            name: None,
            description: None,
            allowed_models: None,
            routes: None,
            budget_id: Some(Some(budget2.id.as_str())),
            max_reasoning_effort: None,
            enabled: None,
        })
        .or_fail();
        let after = db.get_user("user-1").or_fail().or_fail();
        assert_eq!(after.budget_id.as_deref(), Some(budget2.id.as_str()));

        let cleared = db.delete_profile(&profile.id).or_fail();
        assert_eq!(cleared, 1);
        let cleared_user = db.get_user("user-1").or_fail().or_fail();
        assert!(cleared_user.profile_id.is_none());
        assert!(cleared_user.budget_id.is_none());
        assert!(db.enabled_profile_for_user("user-1").or_fail().is_none());
    }

    #[test]
    fn profile_crud_list_and_disabled_reject() {
        let dir = tempfile::tempdir().or_fail();
        let db = Database::open(dir.path().join("test.db")).or_fail();
        let created = db
            .create_profile(CreateProfileParams {
                name: "team",
                description: None,
                allowed_models: &["openai:*".into()],
                routes: &[],
                budget_id: None,
                max_reasoning_effort: None,
                enabled: true,
            })
            .or_fail();
        let listed = db.list_profiles().or_fail();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, created.id);
        assert_eq!(listed[0].user_count, 0);

        db.update_profile(UpdateProfileParams {
            profile_id: &created.id,
            name: Some("team-v2"),
            description: None,
            allowed_models: None,
            routes: None,
            budget_id: None,
            max_reasoning_effort: None,
            enabled: Some(false),
        })
        .or_fail();
        let disabled = db.get_profile(&created.id).or_fail().or_fail();
        assert!(!disabled.enabled);
        assert_eq!(disabled.name, "team-v2");

        let err = db.create_user("u1", None, Some(&created.id)).err_or_fail();
        assert!(err.to_string().contains("disabled"));
    }

    fn budgeted_user(max_budget: f64) -> (tempfile::TempDir, Database) {
        let dir = tempfile::tempdir().or_fail();
        let db = Database::open(dir.path().join("test.db")).or_fail();
        let budget = db.create_budget(max_budget, 86_400, true).or_fail();
        let profile = db
            .create_profile(CreateProfileParams {
                name: "budgeted",
                description: None,
                allowed_models: &["openai:*".into()],
                routes: &[],
                budget_id: Some(&budget.id),
                max_reasoning_effort: None,
                enabled: true,
            })
            .or_fail();
        db.create_user("user-1", None, Some(&profile.id)).or_fail();
        (dir, db)
    }

    #[test]
    fn second_reserve_returns_budget_exceeded() {
        let (_dir, db) = budgeted_user(0.01);
        db.reserve_budget("user-1", "req-a", 0.006).or_fail();
        let err = db.reserve_budget("user-1", "req-b", 0.006).err_or_fail();
        assert!(err.to_string().contains("exceeded budget"));
        assert!((db.user_reserved_usd("user-1").or_fail() - 0.006).abs() < 1e-9);
    }

    #[test]
    fn settle_replaces_hold_with_actual_cost() {
        let (_dir, db) = budgeted_user(1.0);
        db.reserve_budget("user-1", "req-a", 0.20).or_fail();
        db.record_usage(RecordUsageParams {
            key_id: None,
            user_id: "user-1",
            model: "openai:gpt-4o-mini",
            prompt_tokens: 10,
            completion_tokens: 5,
            cost_usd: 0.05,
            request_id: "req-a",
        })
        .or_fail();
        let user = db.get_user("user-1").or_fail().or_fail();
        assert!((user.spend - 0.05).abs() < 1e-9);
        assert!(db.user_reserved_usd("user-1").or_fail().abs() < 1e-9);
    }

    #[test]
    fn release_clears_hold_without_spend() {
        let (_dir, db) = budgeted_user(1.0);
        db.reserve_budget("user-1", "req-a", 0.20).or_fail();
        db.release_budget("req-a").or_fail();
        db.release_budget("req-a").or_fail();
        let user = db.get_user("user-1").or_fail().or_fail();
        assert_eq!(user.spend, 0.0);
        assert!(db.user_reserved_usd("user-1").or_fail().abs() < 1e-9);
    }

    #[test]
    fn expired_reservation_does_not_count() {
        let (_dir, db) = budgeted_user(0.01);
        db.reserve_budget("user-1", "req-old", 0.009).or_fail();
        let stale = (chrono::Utc::now() - chrono::Duration::minutes(RESERVATION_TTL_MINUTES + 1))
            .to_rfc3339();
        db.set_reservation_created_at("req-old", &stale).or_fail();
        db.reserve_budget("user-1", "req-new", 0.009).or_fail();
        assert!((db.user_reserved_usd("user-1").or_fail() - 0.009).abs() < 1e-9);
    }

    #[test]
    fn non_finite_cost_does_not_increase_spend() {
        let (_dir, db) = budgeted_user(1.0);
        db.record_usage(RecordUsageParams {
            key_id: None,
            user_id: "user-1",
            model: "openai:gpt-4o-mini",
            prompt_tokens: 1,
            completion_tokens: 1,
            cost_usd: f64::NAN,
            request_id: "req-nan",
        })
        .or_fail();
        let user = db.get_user("user-1").or_fail().or_fail();
        assert_eq!(user.spend, 0.0);
    }

    fn route_step(
        model: &str,
        until_usd: Option<f64>,
        reasoning_effort: Option<&str>,
    ) -> ProfileRouteStep {
        ProfileRouteStep {
            model: model.to_string(),
            until_usd,
            reasoning_effort: reasoning_effort.map(str::to_string),
        }
    }

    #[test]
    fn select_route_step_follows_spend() {
        let routes = vec![
            route_step("openai:gpt-4o", Some(1.0), Some("high")),
            route_step("openai:gpt-4o-mini", None, Some("low")),
        ];
        assert_eq!(
            select_route_step(&routes, 0.0).or_fail().model,
            "openai:gpt-4o"
        );
        assert_eq!(
            select_route_step(&routes, 0.99).or_fail().model,
            "openai:gpt-4o"
        );
        assert_eq!(
            select_route_step(&routes, 1.0).or_fail().model,
            "openai:gpt-4o-mini"
        );
    }

    #[test]
    fn select_route_step_rejects_spend_past_the_last_cap() {
        let routes = vec![
            route_step("openai:gpt-4o", Some(1.0), None),
            route_step("openai:gpt-4o-mini", Some(2.0), None),
        ];
        let err = select_route_step(&routes, 2.0).err_or_fail();
        assert!(err.to_string().contains("past the last route step"));
    }

    #[test]
    fn profile_route_rejects_a_bad_step() {
        let dir = tempfile::tempdir().or_fail();
        let db = Database::open(dir.path().join("test.db")).or_fail();
        let err = db
            .create_profile(CreateProfileParams {
                name: "bad",
                description: None,
                allowed_models: &[],
                routes: &[route_step("openai:*", Some(1.0), None)],
                budget_id: None,
                max_reasoning_effort: None,
                enabled: true,
            })
            .err_or_fail();
        assert!(err.to_string().contains("exact provider:model"));

        let err = db
            .create_profile(CreateProfileParams {
                name: "bad-order",
                description: None,
                allowed_models: &[],
                routes: &[
                    route_step("openai:gpt-4o", Some(2.0), None),
                    route_step("openai:gpt-4o-mini", Some(1.0), None),
                ],
                budget_id: None,
                max_reasoning_effort: None,
                enabled: true,
            })
            .err_or_fail();
        assert!(err.to_string().contains("must increase"));
    }

    #[test]
    fn active_chat_route_uses_user_spend() {
        let dir = tempfile::tempdir().or_fail();
        let db = Database::open(dir.path().join("test.db")).or_fail();
        let profile = db
            .create_profile(CreateProfileParams {
                name: "sliding",
                description: None,
                allowed_models: &[],
                routes: &[
                    route_step("openai:gpt-4o", Some(1.0), Some("HIGH")),
                    route_step("openai:gpt-4o-mini", None, Some("low")),
                ],
                budget_id: None,
                max_reasoning_effort: Some("medium"),
                enabled: true,
            })
            .or_fail();
        assert_eq!(profile.routes[0].reasoning_effort.as_deref(), Some("high"));
        db.create_user("user-1", None, Some(&profile.id)).or_fail();
        let key = db
            .create_api_key(Some("routed"), "user-1", &[], None, None)
            .or_fail();
        assert!(key.plaintext_key.starts_with("sgw-"));

        let first = db.active_chat_route("user-1").or_fail().or_fail();
        assert_eq!(first.model, "openai:gpt-4o");
        assert_eq!(first.reasoning_effort.as_deref(), Some("high"));
        assert_eq!(first.max_reasoning_effort.as_deref(), Some("medium"));

        db.record_usage(RecordUsageParams {
            key_id: None,
            user_id: "user-1",
            model: "openai:gpt-4o",
            prompt_tokens: 1,
            completion_tokens: 1,
            cost_usd: 1.0,
            request_id: "req-1",
        })
        .or_fail();
        let second = db.active_chat_route("user-1").or_fail().or_fail();
        assert_eq!(second.model, "openai:gpt-4o-mini");
    }
}

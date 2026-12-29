use super::*;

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

    pub(super) fn lock(&self) -> GatewayResult<MutexGuard<'_, Connection>> {
        self.conn
            .lock()
            .map_err(|_| GatewayError::Internal("database lock poisoned".into()))
    }

    pub(super) fn read_conn(&self) -> GatewayResult<DbReadGuard<'_>> {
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
}

pub(super) fn run_migrations(conn: &Connection) -> GatewayResult<()> {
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

pub(super) fn merge_metadata_json(
    existing: Option<&str>,
    patch: &serde_json::Value,
) -> serde_json::Value {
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

pub(super) fn compute_next_reset(conn: &Connection, budget_id: &str) -> GatewayResult<String> {
    let duration_sec: i64 = conn.query_row(
        "SELECT duration_sec FROM budgets WHERE id = ?1",
        params![budget_id],
        |row| row.get(0),
    )?;
    Ok((chrono::Utc::now() + chrono::Duration::seconds(duration_sec)).to_rfc3339())
}

pub(super) fn compute_next_reset_tx(
    tx: &Transaction<'_>,
    budget_id: &str,
) -> GatewayResult<String> {
    let duration_sec: i64 = tx.query_row(
        "SELECT duration_sec FROM budgets WHERE id = ?1",
        params![budget_id],
        |row| row.get(0),
    )?;
    Ok((chrono::Utc::now() + chrono::Duration::seconds(duration_sec)).to_rfc3339())
}

use super::reset::merge_metadata_json;
use super::*;

impl Database {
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

    pub(super) fn list_key_models_in_conn(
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
}

pub(super) fn map_api_key(row: &rusqlite::Row<'_>) -> rusqlite::Result<ApiKeyRecord> {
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

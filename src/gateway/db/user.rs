use super::reset::compute_next_reset;
use super::*;

impl Database {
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

    #[cfg(test)]
    pub(super) fn user_reserved_usd(&self, user_id: &str) -> GatewayResult<f64> {
        let conn = self.lock()?;
        conn.query_row(
            "SELECT reserved_usd FROM users WHERE id = ?1",
            params![user_id],
            |row| row.get(0),
        )
        .map_err(|_| GatewayError::not_found(format!("user {user_id} not found")))
    }
}

pub(super) fn map_user(row: &rusqlite::Row<'_>) -> rusqlite::Result<UserRecord> {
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

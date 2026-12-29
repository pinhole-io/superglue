use super::normalize::{ensure_profile_policy, normalize_profile_routes};
use super::reset::compute_next_reset_tx;
use super::*;

impl Database {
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

    pub(super) fn load_profile_in_conn(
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

    pub(super) fn list_profile_routes_in_conn(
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

    pub(super) fn list_profile_models_in_conn(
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

    pub(super) fn count_profile_users_in_conn(
        &self,
        conn: &Connection,
        profile_id: &str,
    ) -> GatewayResult<u32> {
        let mut stmt = conn.prepare_cached("SELECT COUNT(*) FROM users WHERE profile_id = ?1")?;
        let count: i64 = stmt.query_row(params![profile_id], |row| row.get(0))?;
        Ok(count as u32)
    }
}

pub(super) fn write_profile_routes(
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

pub(super) fn validate_profile_models(allowed_models: &[String]) -> GatewayResult<()> {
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

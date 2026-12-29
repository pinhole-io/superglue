use super::*;

impl Database {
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

    #[cfg(test)]
    pub(super) fn set_reservation_created_at(
        &self,
        request_id: &str,
        created_at: &str,
    ) -> GatewayResult<()> {
        let conn = self.lock()?;
        conn.execute(
            "UPDATE budget_reservations SET created_at = ?1 WHERE request_id = ?2",
            params![created_at, request_id],
        )?;
        Ok(())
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

pub(super) fn map_proxy_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<ProxyProviderStored> {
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

pub(super) fn finite_nonnegative(value: f64) -> f64 {
    if value.is_finite() && value >= 0.0 {
        value
    } else {
        0.0
    }
}

pub(super) fn expire_reservations(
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

pub(super) fn release_reservation(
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

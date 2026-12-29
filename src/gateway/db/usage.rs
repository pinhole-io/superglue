use super::route_reservation::{finite_nonnegative, release_reservation};
use super::*;

impl Database {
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
}

pub(super) fn insert_usage_tx(
    tx: &Transaction<'_>,
    usage: RecordUsageParams<'_>,
) -> GatewayResult<()> {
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

pub(super) fn map_usage(row: &rusqlite::Row<'_>) -> rusqlite::Result<UsageRecord> {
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

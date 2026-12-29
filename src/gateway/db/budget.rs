use super::route_reservation::{expire_reservations, finite_nonnegative, release_reservation};
use super::snapshot::{budget_snapshot_for_reserve, map_budget};
use super::*;

impl Database {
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
}

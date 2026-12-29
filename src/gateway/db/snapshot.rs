use super::*;

/// Reset an expired window and return `(enforce, max_budget, spend, reserved)`.
pub(super) fn budget_snapshot_for_reserve(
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

pub(super) fn map_budget(row: &rusqlite::Row<'_>) -> rusqlite::Result<BudgetRecord> {
    Ok(BudgetRecord {
        id: row.get(0)?,
        max_budget: row.get(1)?,
        duration_sec: row.get(2)?,
        enforce: row.get::<_, i32>(3)? != 0,
        created_at: row.get(4)?,
    })
}

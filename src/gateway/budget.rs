//! Budget enforcement helpers.

use crate::costing::estimate_model_call_cost_usd;
use crate::gateway::db::Database;
use crate::openai::ChatMessage;
use crate::proto;

/// A live budget hold. Drop releases it when the caller did not settle the row.
pub struct BudgetGuard {
    db: Option<Database>,
    request_id: String,
}

impl BudgetGuard {
    pub(crate) fn arm(db: Database, request_id: impl Into<String>) -> Self {
        Self {
            db: Some(db),
            request_id: request_id.into(),
        }
    }

    pub(crate) fn unarmed() -> Self {
        Self {
            db: None,
            request_id: String::new(),
        }
    }

    /// Leave the reservation row in place. [`Database::record_usage`] settles it.
    pub(crate) fn disarm(&mut self) {
        self.db.take();
    }

    /// Remove the hold. A missing row is a successful no-op.
    pub(crate) async fn release(mut self) {
        self.release_now().await;
    }

    async fn release_now(&mut self) {
        let Some(db) = self.db.take() else {
            return;
        };
        let request_id = self.request_id.clone();
        let _ = db
            .run_blocking(move |db| db.release_budget(&request_id))
            .await;
    }
}

impl Drop for BudgetGuard {
    fn drop(&mut self) {
        let Some(db) = self.db.take() else {
            return;
        };
        let request_id = std::mem::take(&mut self.request_id);
        if request_id.is_empty() {
            return;
        }
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                let _ = db
                    .run_blocking(move |db| db.release_budget(&request_id))
                    .await;
            });
        }
    }
}

/// USD hold for one request.
///
/// Prompt tokens are `prompt_chars / 4`. Completion tokens are included only when
/// the client set `max_completion_tokens`. A model with no rate returns `0.0`.
#[must_use]
pub fn estimate_hold_usd(
    model: &str,
    prompt_chars: usize,
    max_completion_tokens: Option<u32>,
) -> f64 {
    let prompt_tokens = u32::try_from(prompt_chars / 4).unwrap_or(u32::MAX);
    let completion_tokens = max_completion_tokens.unwrap_or(0);
    let usage = proto::Usage {
        prompt_tokens,
        completion_tokens,
        total_tokens: prompt_tokens.saturating_add(completion_tokens),
        cached_tokens: None,
        reasoning_tokens: None,
        cost_usd: None,
    };
    hold_from_cost(estimate_model_call_cost_usd(model, &usage))
}

fn hold_from_cost(cost: f64) -> f64 {
    if cost.is_finite() && cost > 0.0 {
        cost
    } else {
        0.0
    }
}

/// Character count of message text used for the prompt side of a hold.
#[must_use]
pub fn message_prompt_chars(messages: &[ChatMessage]) -> usize {
    messages
        .iter()
        .map(|message| {
            message
                .content
                .as_ref()
                .map_or(0, |content| content.text_summary_len())
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::fixture::Fixture as _;
    use crate::gateway::db::CreateProfileParams;

    /// Database with 0.6 of a 1.0 budget held by `held`.
    fn held_budget() -> (tempfile::TempDir, Database) {
        let dir = tempfile::tempdir().or_fail();
        let db = Database::open(dir.path().join("budget.db")).or_fail();
        let budget = db.create_budget(1.0, 86_400, true).or_fail();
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
        db.reserve_budget("user-1", "held", 0.6).or_fail();
        (dir, db)
    }

    fn has_room(db: &Database) -> bool {
        let reserved = db.reserve_budget("user-1", "probe", 0.6).is_ok();
        db.release_budget("probe").or_fail();
        reserved
    }

    #[test]
    fn release_frees_the_hold() {
        let (_dir, db) = held_budget();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .or_fail();
        let guard = BudgetGuard::arm(db.clone(), "held");
        assert!(!has_room(&db));
        // Check inside the same task: work spawned by `Drop` cannot run yet.
        let freed = runtime.block_on(async {
            guard.release().await;
            has_room(&db)
        });
        assert!(freed);
    }

    #[tokio::test]
    async fn drop_frees_the_hold() {
        let (_dir, db) = held_budget();
        drop(BudgetGuard::arm(db.clone(), "held"));
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while !has_room(&db) {
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        })
        .await
        .or_fail_with("dropped guard releases its hold");
    }

    #[tokio::test]
    async fn disarmed_and_unarmed_guards_keep_the_hold() {
        let (_dir, db) = held_budget();
        let mut guard = BudgetGuard::arm(db.clone(), "held");
        guard.disarm();
        guard.release().await;
        BudgetGuard::unarmed().release().await;
        assert!(!has_room(&db));
    }

    #[test]
    fn hold_counts_one_prompt_token_per_four_chars() {
        let usage = proto::Usage {
            prompt_tokens: 250,
            completion_tokens: 40,
            total_tokens: 290,
            ..Default::default()
        };
        let expected = estimate_model_call_cost_usd("openai:gpt-4o-mini", &usage);
        assert!(expected > 0.0);
        assert_eq!(
            estimate_hold_usd("openai:gpt-4o-mini", 1_003, Some(40)),
            expected
        );
        assert_eq!(estimate_hold_usd("unknown-model", 1_000, Some(40)), 0.0);
    }

    #[test]
    fn hold_rejects_invalid_costs() {
        for cost in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, -0.0] {
            assert_eq!(hold_from_cost(cost).to_bits(), 0.0f64.to_bits(), "{cost}");
        }
        assert_eq!(hold_from_cost(0.25), 0.25);
    }

    #[test]
    fn prompt_chars_sum_message_text() {
        let text = |content: &str| ChatMessage {
            role: "user".into(),
            content: Some(content.into()),
            ..Default::default()
        };
        assert_eq!(message_prompt_chars(&[]), 0);
        assert_eq!(
            message_prompt_chars(&[text("abc"), ChatMessage::default(), text("defgh")]),
            8
        );
    }

    fn model_name() -> impl Strategy<Value = String> {
        prop_oneof![
            any::<String>(),
            Just("openai:gpt-4o-mini".to_string()),
            Just("openai:gpt-5.4-nano".to_string()),
            Just("openai:o4-mini".to_string()),
        ]
    }

    proptest! {
        #[test]
        fn hold_is_finite_and_non_negative(
            model in model_name(),
            prompt_chars in any::<usize>(),
            max_completion_tokens in any::<Option<u32>>(),
        ) {
            let hold = estimate_hold_usd(&model, prompt_chars, max_completion_tokens);
            prop_assert!(hold.is_finite());
            prop_assert!(hold >= 0.0);
        }

        #[test]
        fn larger_requests_never_hold_less(
            prompt_chars in 0usize..1_000_000,
            completion in 0u32..1_000_000,
            extra in 1u32..10_000,
        ) {
            let model = "openai:gpt-4o-mini";
            let base = estimate_hold_usd(model, prompt_chars, Some(completion));
            let more_prompt = estimate_hold_usd(model, prompt_chars + extra as usize, Some(completion));
            let more_completion = estimate_hold_usd(model, prompt_chars, Some(completion + extra));
            prop_assert!(more_prompt >= base);
            prop_assert!(more_completion > base);
        }
    }
}

use super::*;

#[tokio::test]
async fn redacts_openai_key() {
    let g = SecretRedactGuardrail::new();
    let (outcome, _) = match g
        .check(
            GuardrailStage::Output,
            "key sk-abcdefghijklmnopqrstuvwxyz123456",
        )
        .await
    {
        GuardrailOutcome::Allow(s) => (s, ()),
        GuardrailOutcome::Block(r) => panic!("unexpected block: {r}"),
    };
    assert!(outcome.contains("[REDACTED]"));
    assert!(!outcome.contains("sk-abc"));
}

#[tokio::test]
async fn leaves_prose_intact() {
    let g = SecretRedactGuardrail::new();
    let text = "Use cargo test to run the suite.";
    match g.check(GuardrailStage::Output, text).await {
        GuardrailOutcome::Allow(s) => assert_eq!(s, text),
        GuardrailOutcome::Block(r) => panic!("unexpected block: {r}"),
    }
}

#[tokio::test]
async fn pii_prefilter_redacts_all_categories_and_skips_clean_prose() {
    let g = PiiRedactGuardrail::new();
    let clean = "No sensitive tokens here, just 42 items and 1234 widgets.";
    match g.check(GuardrailStage::Input, clean).await {
        GuardrailOutcome::Allow(s) => assert_eq!(s, clean),
        GuardrailOutcome::Block(r) => panic!("unexpected block: {r}"),
    }

    let email_only = "Reach me at alice@example.com for details.";
    match g.check(GuardrailStage::Input, email_only).await {
        GuardrailOutcome::Allow(s) => assert_eq!(s, "Reach me at [REDACTED] for details."),
        GuardrailOutcome::Block(r) => panic!("unexpected block: {r}"),
    }

    let mixed =
        "Call +1 (555) 123-4567, SSN 123-45-6789, card 4111-2222-3333-4444, or bob@test.org.";
    match g.check(GuardrailStage::Output, mixed).await {
        GuardrailOutcome::Allow(s) => {
            assert!(!s.contains("4567"));
            assert!(!s.contains("6789"));
            assert!(!s.contains("4444"));
            assert!(!s.contains("bob@test.org"));
        }
        GuardrailOutcome::Block(r) => panic!("unexpected block: {r}"),
    }
}

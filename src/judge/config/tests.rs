use super::*;

use crate::fixture::{Fixture as _, FixtureError as _};

#[test]
fn rejects_output_for_unknown_question() {
    let err = JudgeConfig::from_json(
        r#"{
                "id": "sample",
                "questions": {
                    "gate": { "type": "noul", "instructions": "Urgent?" }
                },
                "outputs": [{ "kind": "noul", "name": "urgent", "from": "missing" }]
            }"#,
    )
    .err_or_fail_with("source");
    assert!(matches!(
        err,
        JudgeError::Config("output source is missing")
    ));
}

#[test]
fn parses_choice_map() {
    let config = JudgeConfig::from_json(
        r#"{
                "id": "sample",
                "questions": {
                    "gate": {
                        "type": "choice",
                        "instructions": "Which gate?",
                        "options": { "brief": "Plan first.", "direct": "Answer now." }
                    }
                },
                "outputs": [{
                    "kind": "choice",
                    "name": "expand",
                    "from": "gate",
                    "map": { "brief": true, "direct": false },
                    "required": true
                }]
            }"#,
    )
    .or_fail_with("config");
    assert_eq!(config.model, "typesafe:jev-latest");
    assert_eq!(config.timeout_ms, 400);
    assert!(matches!(
        &config.outputs[0],
        OutputSpec::Choice { required: true, .. }
    ));
}

#[test]
fn builder_makes_a_choice_and_rejects_a_dangling_output() {
    use crate::judge::JudgeBuilder;

    let config = JudgeBuilder::new("sample")
        .choice("gate", "Which gate?")
        .option("brief", "Plan first.")
        .option("direct", "Answer now.")
        .done()
        .choice_output("expand", "gate")
        .map_bool("brief", true)
        .map_bool("direct", false)
        .required()
        .done()
        .build()
        .or_fail_with("choice judge");
    assert!(config.validate().is_ok());
    assert!(matches!(
        config.questions.get("gate"),
        Some(QuestionSpec::Choice { .. })
    ));

    let err = JudgeBuilder::new("sample")
        .choice("gate", "Which gate?")
        .done()
        .choice_output("expand", "missing")
        .done()
        .build()
        .err_or_fail_with("dangling output");
    assert!(matches!(
        err,
        JudgeError::Config("output source is missing")
    ));
}

#[test]
fn triage_json_matches_the_builder() {
    use crate::judge::{JudgeBuilder, OnError};

    let built = JudgeBuilder::new("example.triage")
        .on_error(OnError::Error)
        .state_chars(240)
        .choice("department", "Which team should handle this ticket?")
        .option("billing", "Payment or subscription issues")
        .option("technical", "Bugs or integration problems")
        .option("sales", "Pricing or account questions")
        .done()
        .noul(
            "is_urgent",
            "The message conveys urgency or time-sensitivity",
        )
        .done()
        .score("frustration", "How frustrated the customer appears")
        .level("Calm, just stating facts")
        .level("Frustrated but civil")
        .level("Very angry, strong language")
        .done()
        .choice_output("team", "department")
        .map_text("billing", "Billing")
        .map_text("technical", "Support")
        .map_text("sales", "Sales")
        .emit_confidence()
        .done()
        .noul_output("urgent", "is_urgent")
        .threshold(0.5)
        .done()
        .score_output("frustration", "frustration")
        .done()
        .repeat_noul(
            "matches",
            "Does this ticket match the known issue in the item?",
        )
        .id_prefix("issue:")
        .threshold(0.5)
        .done()
        .build()
        .or_fail_with("triage judge");
    let loaded = JudgeConfig::from_json(super::TRIAGE_JSON).or_fail_with("triage json");
    assert_eq!(built, loaded);
}

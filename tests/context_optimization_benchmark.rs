//! Ordering invariants for context-optimization benchmarks (wiremock).

#[path = "../benches/support/wiremock_scenario.rs"]
mod wiremock_scenario;

use wiremock_scenario::{
    BENCH_CONFIGS, ConversationProfile, FAT_RAW_CHARS, chat_options_for_fat_run,
    run_scenario_with_raw,
};

use superglue::fixture::Fixture as _;

#[tokio::test]
async fn fat_payloads_code_mode_uses_fewer_tokens_than_standard() {
    for profile in ConversationProfile::ALL {
        let standard_cfg = BENCH_CONFIGS
            .iter()
            .find(|cfg| cfg.label == "standard")
            .or_fail_with("standard config");
        let code_cfg = BENCH_CONFIGS
            .iter()
            .find(|cfg| cfg.label == "code")
            .or_fail_with("code config");
        let code_condense_cfg = BENCH_CONFIGS
            .iter()
            .find(|cfg| cfg.label == "code_condense")
            .or_fail_with("code_condense config");

        let (_std_out, standard) = run_scenario_with_raw(
            chat_options_for_fat_run(standard_cfg, *profile),
            *profile,
            FAT_RAW_CHARS,
        )
        .await
        .unwrap_or_else(|_| panic!("{} standard fat scenario", profile.name()));
        let (_code_out, code) = run_scenario_with_raw(
            chat_options_for_fat_run(code_cfg, *profile),
            *profile,
            FAT_RAW_CHARS,
        )
        .await
        .unwrap_or_else(|_| panic!("{} code fat scenario", profile.name()));
        let (_cc_out, code_condense) = run_scenario_with_raw(
            chat_options_for_fat_run(code_condense_cfg, *profile),
            *profile,
            FAT_RAW_CHARS,
        )
        .await
        .unwrap_or_else(|_| panic!("{} code_condense fat scenario", profile.name()));

        assert!(standard.llm_rounds > 0);
        assert!(standard.tool_calls > 0);
        assert!(standard.peak_context_msgs > 0);
        assert!(standard.peak_tools > 0);
        assert!(standard.cum_prompt_tokens > 0);
        assert!(
            standard.completed,
            "{} standard fat chain should complete",
            profile.name()
        );
        assert!(
            code.completed,
            "{} code fat chain should complete",
            profile.name()
        );
        assert!(
            code_condense.completed,
            "{} code_condense fat chain should complete",
            profile.name()
        );

        assert!(
            code.cum_total_tokens < standard.cum_total_tokens,
            "{}: code ({}) should beat standard ({}) on fat payloads",
            profile.name(),
            code.cum_total_tokens,
            standard.cum_total_tokens
        );
        assert!(
            code_condense.cum_total_tokens < standard.cum_total_tokens,
            "{}: code_condense ({}) should beat standard ({}) on fat payloads",
            profile.name(),
            code_condense.cum_total_tokens,
            standard.cum_total_tokens
        );
        assert!(
            code.history_bytes < standard.history_bytes,
            "{}: code history ({} bytes) should be smaller than standard ({} bytes)",
            profile.name(),
            code.history_bytes,
            standard.history_bytes
        );
        let blob = "x".repeat(256);
        let standard_has_dump = serde_json::to_string(&_std_out.messages)
            .unwrap_or_default()
            .contains(&blob);
        let code_has_dump = serde_json::to_string(&_code_out.messages)
            .unwrap_or_default()
            .contains(&blob);
        assert!(
            standard_has_dump,
            "{}: standard chat should retain the raw dump",
            profile.name()
        );
        assert!(
            !code_has_dump,
            "{}: code chat should not re-enter the raw dump after JS reduction",
            profile.name()
        );
    }
}

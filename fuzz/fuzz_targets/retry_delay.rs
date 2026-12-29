#![no_main]

use libfuzzer_sys::fuzz_target;
use superglue::http::RetryPolicy;

fuzz_target!(|input: (u64, u64, u64, u32)| {
    let (initial_interval_ms, max_interval_ms, multiplier_bits, attempt) = input;
    let policy = RetryPolicy {
        initial_interval_ms,
        max_interval_ms,
        multiplier: f64::from_bits(multiplier_bits),
        ..RetryPolicy::default()
    };
    assert!(policy.delay_ms_for_attempt(attempt) <= max_interval_ms);
});

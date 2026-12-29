#![no_main]

use libfuzzer_sys::fuzz_target;
use superglue::providers::{parse_model_ref, wire_model_id};

fuzz_target!(|input: &str| {
    let parsed = parse_model_ref(input);
    assert_eq!(parsed.raw, input.trim());
    assert!(parsed.raw.ends_with(&parsed.model));

    let reparsed = parse_model_ref(&parsed.qualified());
    assert_eq!(reparsed.provider, parsed.provider);
    assert_eq!(reparsed.capability, parsed.capability);
    assert_eq!(reparsed.model, parsed.model);

    let direct = wire_model_id(&parsed, parsed.provider.default_base_url(), parsed.provider);
    assert_eq!(direct, parsed.model);
});

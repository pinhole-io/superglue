//! Read `OPENAI_API_KEY` or exit.

use std::process;

pub fn require_api_key() -> String {
    match std::env::var("OPENAI_API_KEY") {
        Ok(k) if !k.is_empty() => k,
        _ => {
            eprintln!("Set OPENAI_API_KEY to run this example.");
            process::exit(1);
        }
    }
}

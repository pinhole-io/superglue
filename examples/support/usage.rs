//! Usage summary for example output.

use superglue::chat::CompletionOutcome;

pub fn usage_line(outcome: &CompletionOutcome) -> String {
    match &outcome.usage {
        Some(u) => format!(
            "usage: prompt={} completion={} total={}",
            u.prompt_tokens, u.completion_tokens, u.total_tokens
        ),
        None => "usage: n/a".to_string(),
    }
}

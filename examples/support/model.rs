//! Resolve the example model from `OPENAI_MODEL`.

pub const DEFAULT_MODEL: &str = "gpt-6-luna";

pub fn model() -> String {
    std::env::var("OPENAI_MODEL").unwrap_or_else(|_| DEFAULT_MODEL.to_string())
}

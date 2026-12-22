//! Resolve the example base URL from `OPENAI_BASE_URL`.

pub fn base_url() -> String {
    let key = std::env::var("OPENAI_API_KEY").unwrap_or_default();
    if key.starts_with("sk-") {
        std::env::var("OPENAI_BASE_URL").unwrap_or_else(|_| "https://api.openai.com".to_string())
    } else {
        std::env::var("OPENAI_BASE_URL").unwrap_or_else(|_| "http://localhost:11434".to_string())
    }
}

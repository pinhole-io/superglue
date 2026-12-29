use super::*;

pub(super) fn format_sse_error_object(err: &Value) -> Option<String> {
    let code = err
        .get("code")
        .or_else(|| err.get("type"))
        .and_then(|c| c.as_str())
        .filter(|c| !c.is_empty());
    let message = err
        .get("message")
        .and_then(|m| m.as_str())
        .filter(|m| !m.is_empty());
    match (code, message) {
        (Some(c), Some(m)) => Some(format!("{c}: {m}")),
        (Some(c), None) => Some(c.to_string()),
        (None, Some(m)) => Some(m.to_string()),
        _ => None,
    }
}

pub(super) fn extract_sse_error_message(v: &Value) -> Option<String> {
    if let Some(err) = v
        .pointer("/response/error")
        .and_then(format_sse_error_object)
    {
        return Some(err);
    }
    if let Some(err) = v.get("error").and_then(format_sse_error_object) {
        return Some(err);
    }
    v.get("message")
        .and_then(|m| m.as_str())
        .filter(|m| !m.is_empty())
        .map(str::to_string)
}

pub(super) fn extract_stream_delta(v: &Value) -> Option<String> {
    v.get("delta")
        .and_then(|d| d.as_str())
        .map(str::to_string)
        .or_else(|| {
            v.pointer("/delta/text")
                .and_then(|t| t.as_str())
                .map(str::to_string)
        })
        .or_else(|| v.get("text").and_then(|t| t.as_str()).map(str::to_string))
        .or_else(|| {
            v.pointer("/part/text")
                .and_then(|t| t.as_str())
                .map(str::to_string)
        })
}

pub(super) fn resolve_sse_event_type(sse_event: Option<&str>, v: &Value) -> String {
    if let Some(t) = v
        .get("type")
        .and_then(|t| t.as_str())
        .filter(|t| !t.is_empty())
    {
        return t.to_string();
    }
    sse_event
        .filter(|e| !e.is_empty())
        .unwrap_or_default()
        .to_string()
}

//! AAAK lossless shorthand encoding (GlueLLM parity).

use serde_json::Value;

use crate::openai::{ChatMessage, MessageContent, ToolCall};

mod flatten;

use flatten::{push_formatted_tool_args, push_formatted_tool_result};

pub(crate) const AAAK_PREAMBLE_MARKER: &str = "[AAAK decoding hint]";

const AAAK_DECODE_HINT: &str = "Decode [AAAK CTX] and [AT]: USR:/AST: turns; T:name()→result for tools (args only when same name used twice).\n\
Lists [a,b,c]; ordered steps 1→2→3; config key=val; schema col:purpose; \
security attrs verbatim (HttpOnly,Secure,SameSite=Strict).";

pub(crate) const COMPRESS_SYSTEM: &str = "You are an expert lossless compressor. Convert the transcript into AAAK shorthand. \
You MUST recover every technical fact exactly — especially rate-limit layers, \
schema column purposes, cookie flags, and numbered steps.\n\n\
AAAK lossless shorthand — rules:\n\
ROLES: USR: AST: T:name()→val | T:name(key=val)→val (args only when disambiguating)\n\
LISTS: items in [] brackets: [a,b,c] | ordered steps: 1→2→3→4\n\
ATTRS: keep security/config attrs verbatim: HttpOnly,Secure,SameSite=Strict\n\
SCHEMA: col:purpose notation: replaced_by:replay_detect\n\
CONFIG: key=val pairs: timeout_ms=8500 | pool_size=10\n\
NUMBERS: preserve exact values, units: 847errors | 15min | 8500ms\n\
FACTS: separate with | ; chain with → ; relate with .\n\
BREVITY: 3-4 char handles for names only, never for config keys or values\n\n\
When you see [AT] blocks, first decode them (T:name()→val) then re-encode \
the extracted facts using the same rules. Output ONLY the AAAK-encoded lines \
(no markdown fences, no preamble). Every fact from the transcript must be \
recoverable from your encoding. No explanations.";

pub(crate) const COMPRESS_USER_PREFIX: &str =
    "Encode in AAAK. MUST preserve ALL technical facts exactly. Output ONLY AAAK lines.\n\n";

pub struct AaakCompressor;

impl AaakCompressor {
    #[must_use]
    pub fn get_spec_preamble() -> String {
        format!("{AAAK_PREAMBLE_MARKER}\n{AAAK_DECODE_HINT}")
    }

    pub fn ensure_preamble_in_system(message: &mut ChatMessage) {
        let Some(MessageContent::Text(content)) = message.content.as_mut() else {
            return;
        };
        if content.contains(AAAK_PREAMBLE_MARKER) {
            return;
        }
        let trimmed = content.trim_end();
        *content = format!("{trimmed}\n\n{}", Self::get_spec_preamble());
    }

    /// Deterministic `[AT]` block for one tool round (no LLM call).
    #[must_use]
    pub fn encode_tool_round(
        tool_calls: &[ToolCall],
        tool_messages: &[ChatMessage],
        id_to_name: &std::collections::HashMap<String, String>,
    ) -> String {
        let mut args_by_id: std::collections::HashMap<&str, &str> =
            std::collections::HashMap::with_capacity(tool_calls.len());
        for tc in tool_calls {
            args_by_id.insert(tc.id.as_str(), tc.function.arguments.as_str());
        }

        let mut name_counts =
            std::collections::HashMap::<&str, usize>::with_capacity(id_to_name.len());
        for name in id_to_name.values() {
            *name_counts.entry(name.as_str()).or_insert(0) += 1;
        }

        let mut out = String::from("[AT]\n");
        for (idx, tool_msg) in tool_messages.iter().enumerate() {
            if idx > 0 {
                out.push_str(" | ");
            }
            let tc_id = tool_msg.tool_call_id.as_deref().unwrap_or("");
            let name = id_to_name.get(tc_id).map(String::as_str).unwrap_or(tc_id);
            let args = args_by_id.get(tc_id).copied().unwrap_or("{}");
            let raw = tool_msg
                .content
                .as_ref()
                .and_then(|c| c.as_text())
                .unwrap_or("");
            out.push_str("T:");
            out.push_str(name);
            out.push('(');
            if name_counts.get(name).copied().unwrap_or(0) > 1 {
                push_formatted_tool_args(&mut out, args);
            }
            out.push_str(")→");
            push_formatted_tool_result(&mut out, raw, 2000);
        }
        out
    }

    pub(crate) fn encode_tool_round_refs(
        tool_calls: &[ToolCall],
        tool_messages: &[ChatMessage],
        id_to_call: &std::collections::HashMap<&str, (&str, &str)>,
    ) -> String {
        let mut name_counts =
            std::collections::HashMap::<&str, usize>::with_capacity(id_to_call.len());
        for &(name, _) in id_to_call.values() {
            *name_counts.entry(name).or_insert(0) += 1;
        }

        let mut out = String::with_capacity(64 + tool_messages.len() * 128);
        out.push_str("[AT]\n");
        for (idx, tool_msg) in tool_messages.iter().enumerate() {
            if idx > 0 {
                out.push_str(" | ");
            }
            let tc_id = tool_msg.tool_call_id.as_deref().unwrap_or("");
            let (name, args) = id_to_call.get(tc_id).copied().unwrap_or_else(|| {
                tool_calls
                    .iter()
                    .find(|tc| tc.id == tc_id)
                    .map(|tc| (tc.function.name.as_str(), tc.function.arguments.as_str()))
                    .unwrap_or((tc_id, "{}"))
            });
            let raw = tool_msg
                .content
                .as_ref()
                .and_then(|c| c.as_text())
                .unwrap_or("");
            out.push_str("T:");
            out.push_str(name);
            out.push('(');
            if name_counts.get(name).copied().unwrap_or(0) > 1 {
                push_formatted_tool_args(&mut out, args);
            }
            out.push_str(")→");
            push_formatted_tool_result(&mut out, raw, 2000);
        }
        out
    }
}

pub(crate) fn message_text(msg: &ChatMessage) -> String {
    msg.content
        .as_ref()
        .and_then(|c| c.as_text())
        .unwrap_or("")
        .to_string()
}

pub(crate) fn extract_aaak_ctx_inner(text: &str) -> Option<String> {
    let trimmed = text.trim();
    if !trimmed.contains("[AAAK CTX]") {
        return None;
    }
    let without_open = trimmed.split("[AAAK CTX]").nth(1).unwrap_or(trimmed);
    let inner = without_open
        .split("[/AAAK CTX]")
        .next()
        .unwrap_or(without_open)
        .trim();
    if inner.is_empty() {
        None
    } else {
        Some(inner.to_string())
    }
}

/// Merge already-compressed AAAK context with newer turns without another LLM call.
pub(crate) fn passthrough_aaak_context(messages: &[ChatMessage]) -> String {
    let mut parts = Vec::new();
    for msg in messages {
        let text = message_text(msg).trim().to_string();
        if text.contains("[AAAK CTX]") {
            if let Some(inner) = extract_aaak_ctx_inner(&text) {
                parts.push(inner);
            }
            continue;
        }
        if text.starts_with("[AT]") {
            parts.push(text);
            continue;
        }
        match msg.role.as_str() {
            "user" => parts.push(format!("USR: {text}")),
            "assistant" => parts.push(format!("AST: {text}")),
            _ => parts.push(text),
        }
    }
    parts.join("\n")
}

/// When condensing replaces a tool round, tell the model not to re-invoke the same tools.
pub(crate) const CONDENSE_ANTI_LOOP_SUFFIX: &str = "\n(completed tool results for this round — do not re-invoke these same tool calls; \
     you may call new tools if still needed to finish the user request)";

pub(crate) fn passthrough_at_messages(messages: &[ChatMessage]) -> String {
    let mut parts = Vec::new();
    for msg in messages {
        let content = message_text(msg).trim().to_string();
        match msg.role.as_str() {
            "assistant" if content.starts_with("[AT]") => parts.push(content),
            "user" => parts.push(format!("USR: {content}")),
            "assistant" => parts.push(format!("AST: {content}")),
            "tool" => {
                let tc_id = msg.tool_call_id.as_deref().unwrap_or("");
                parts.push(format!("TOOL_RESULT[{tc_id}]: {content}"));
            }
            role => parts.push(format!("{}: {content}", role.to_uppercase())),
        }
    }
    parts.join("\n")
}

pub(crate) fn transcript_from_messages(messages: &[ChatMessage]) -> String {
    let mut lines = Vec::new();
    for msg in messages {
        match msg.role.as_str() {
            "tool" => {
                let tc_id = msg.tool_call_id.as_deref().unwrap_or("");
                let body = message_text(msg);
                lines.push(format!("TOOL_RESULT[{tc_id}]: {body}"));
            }
            "assistant" if msg.tool_calls.as_ref().is_some_and(|t| !t.is_empty()) => {
                let mut tc_parts = Vec::new();
                for tc in msg.tool_calls.as_ref().unwrap_or(&vec![]) {
                    tc_parts.push(format!("{}({})", tc.function.name, tc.function.arguments));
                }
                let content = message_text(msg);
                let suffix = if tc_parts.is_empty() {
                    String::new()
                } else {
                    format!(" | calls: {}", tc_parts.join(", "))
                };
                lines.push(format!("ASSISTANT:{suffix}\n{content}").trim().to_string());
            }
            _ => {
                let content = message_text(msg);
                lines.push(format!("{}: {content}", msg.role.to_uppercase()));
            }
        }
    }
    lines.join("\n")
}

fn push_escaped_aaak_value(out: &mut String, value: &str, max_len: usize) {
    let mut chars_written = 0usize;
    let mut buf = String::with_capacity(value.len().min(max_len));
    let mut truncated = false;
    for ch in value.chars() {
        let (rep, len) = match ch {
            '\n' => ("\\n", 2),
            '\r' => ("\\r", 2),
            '|' => ("\\|", 2),
            _ => {
                if chars_written + 1 > max_len {
                    truncated = true;
                    break;
                }
                buf.push(ch);
                chars_written += 1;
                continue;
            }
        };
        if chars_written + len > max_len {
            truncated = true;
            break;
        }
        buf.push_str(rep);
        chars_written += len;
    }
    if truncated {
        let keep = max_len.saturating_sub(3);
        let cut = buf
            .char_indices()
            .nth(keep)
            .map_or(buf.len(), |(idx, _)| idx);
        out.push_str(&buf[..cut]);
        out.push_str("...");
    } else {
        out.push_str(&buf);
    }
}

fn push_scalar_for_flatten(out: &mut String, v: &Value) {
    use std::fmt::Write as _;
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                let _ = write!(out, "{i}");
            } else if let Some(f) = n.as_f64() {
                let s = format!("{f:.15}");
                out.push_str(s.trim_end_matches('0').trim_end_matches('.'));
            } else {
                let _ = write!(out, "{n}");
            }
        }
        Value::String(s) => {
            let needs_quotes = s.is_empty() || s.contains([' ', '\t', '"', '=']);
            if needs_quotes {
                out.push('"');
            }
            for ch in s.chars() {
                match ch {
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '|' => out.push_str("\\|"),
                    '"' if needs_quotes => out.push_str("\\\""),
                    _ => out.push(ch),
                }
            }
            if needs_quotes {
                out.push('"');
            }
        }
        _ => {
            let rendered = v.to_string();
            push_scalar_for_flatten(out, &Value::String(rendered));
        }
    }
}

struct FlattenSink<'a> {
    out: &'a mut String,
    start_len: usize,
    max_len: usize,
    chars_written: usize,
    truncated: bool,
}

#[cfg(test)]
mod tests;

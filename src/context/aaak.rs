//! AAAK lossless shorthand encoding (GlueLLM parity).

use serde_json::Value;

use crate::openai::{ChatMessage, MessageContent, ToolCall};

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

impl<'a> FlattenSink<'a> {
    fn new(out: &'a mut String, max_len: usize) -> Self {
        let start_len = out.len();
        Self {
            out,
            start_len,
            max_len,
            chars_written: 0,
            truncated: false,
        }
    }

    fn push_line_str(&mut self, s: &str) {
        if self.truncated {
            return;
        }
        let line_chars = s.chars().count();
        // Leading "\n  " adds 3 chars.
        if self.chars_written + 3 + line_chars > self.max_len {
            self.out.push_str("\n  ");
            self.chars_written += 3;
            let remain = self.max_len.saturating_sub(self.chars_written);
            for ch in s.chars().take(remain) {
                self.out.push(ch);
                self.chars_written += 1;
            }
            self.truncated = true;
            return;
        }
        self.out.push_str("\n  ");
        self.out.push_str(s);
        self.chars_written += 3 + line_chars;
    }

    fn finish(self) {
        if !self.truncated {
            return;
        }
        let keep = self.max_len.saturating_sub(3);
        let tail = &self.out[self.start_len..];
        let cut = tail
            .char_indices()
            .nth(keep)
            .map_or(self.out.len(), |(idx, _)| self.start_len + idx);
        self.out.truncate(cut);
        self.out.push_str("...");
    }
}

fn flatten_dict_into(d: &serde_json::Map<String, Value>, prefix: &str, sink: &mut FlattenSink<'_>) {
    if sink.truncated {
        return;
    }
    if d.is_empty() {
        if prefix.is_empty() {
            sink.push_line_str("<empty>");
        } else {
            sink.push_line_str(&format!("{prefix}=<empty>"));
        }
        return;
    }
    let mut keys: Vec<&str> = d.keys().map(String::as_str).collect();
    keys.sort_unstable();
    let mut line = String::new();
    for k in keys {
        if sink.truncated {
            break;
        }
        let v = &d[k];
        let p = if prefix.is_empty() {
            k.to_string()
        } else {
            format!("{prefix}.{k}")
        };
        match v {
            Value::Object(nested) => flatten_dict_into(nested, &p, sink),
            Value::Array(arr) => flatten_list_into(arr, &p, sink),
            _ => {
                line.clear();
                line.push_str(&p);
                line.push('=');
                push_scalar_for_flatten(&mut line, v);
                sink.push_line_str(&line);
            }
        }
    }
}

fn flatten_list_into(arr: &[Value], prefix: &str, sink: &mut FlattenSink<'_>) {
    use std::fmt::Write as _;
    if sink.truncated {
        return;
    }
    if arr.is_empty() {
        if prefix.is_empty() {
            sink.push_line_str("<empty>");
        } else {
            sink.push_line_str(&format!("{prefix}=[]"));
        }
        return;
    }
    let mut line = String::new();
    for (i, item) in arr.iter().enumerate() {
        if sink.truncated {
            break;
        }
        let label = if prefix.is_empty() {
            format!("[{i}]")
        } else {
            format!("{prefix}[{i}]")
        };
        match item {
            Value::Object(map) => {
                let mut keys: Vec<&str> = map.keys().map(String::as_str).collect();
                keys.sort_unstable();
                line.clear();
                let mut has_scalar = false;
                let mut has_nested = false;
                for &k in &keys {
                    let v = &map[k];
                    if matches!(v, Value::Object(_) | Value::Array(_)) {
                        has_nested = true;
                        continue;
                    }
                    if !has_scalar {
                        line.push_str(&label);
                        has_scalar = true;
                    }
                    line.push(' ');
                    line.push_str(k);
                    line.push('=');
                    push_scalar_for_flatten(&mut line, v);
                }
                if has_scalar {
                    sink.push_line_str(&line);
                } else if !has_nested {
                    line.clear();
                    let _ = write!(line, "{label} <empty>");
                    sink.push_line_str(&line);
                }
                if has_nested && !sink.truncated {
                    for &k in &keys {
                        if sink.truncated {
                            break;
                        }
                        let v = &map[k];
                        match v {
                            Value::Object(o) => {
                                let sub = format!("{label}.{k}");
                                flatten_dict_into(o, &sub, sink);
                            }
                            Value::Array(a) => {
                                let sub = format!("{label}.{k}");
                                flatten_list_into(a, &sub, sink);
                            }
                            _ => {}
                        }
                    }
                }
            }
            Value::Array(a) => flatten_list_into(a, &label, sink),
            _ => {
                line.clear();
                line.push_str(&label);
                line.push('=');
                push_scalar_for_flatten(&mut line, item);
                sink.push_line_str(&line);
            }
        }
    }
}

fn push_truncated_str(out: &mut String, s: &str, max_len: usize) {
    if s.len() <= max_len {
        out.push_str(s);
        return;
    }
    if let Some((cut, _)) = s.char_indices().nth(max_len) {
        let keep = max_len.saturating_sub(3);
        let prefix_end = s.char_indices().nth(keep).map_or(cut, |(idx, _)| idx);
        out.push_str(&s[..prefix_end]);
        out.push_str("...");
    } else {
        out.push_str(s);
    }
}

fn push_formatted_tool_result(out: &mut String, raw: &str, max_len: usize) {
    let s = raw.trim();
    if (s.starts_with('{') || s.starts_with('['))
        && let Ok(obj) = serde_json::from_str::<Value>(s)
    {
        let mut sink = FlattenSink::new(out, max_len);
        match &obj {
            Value::Object(d) => flatten_dict_into(d, "", &mut sink),
            Value::Array(a) => flatten_list_into(a, "", &mut sink),
            other => {
                let mut line = String::new();
                push_scalar_for_flatten(&mut line, other);
                sink.push_line_str(&line);
            }
        }
        sink.finish();
        return;
    }
    if s.contains('\n') {
        let mut line_iter = s.lines();
        if let Some(first) = line_iter.next() {
            let header = first.trim();
            if header.contains(',') && !header.contains(':') {
                let comma_count = header.bytes().filter(|&b| b == b',').count();
                let mut data_rows: Vec<&str> = Vec::new();
                for ln in line_iter {
                    if ln.trim().bytes().filter(|&b| b == b',').count() == comma_count {
                        data_rows.push(ln);
                    }
                }
                if data_rows.len() >= 2 {
                    let col_names: Vec<&str> = header.split(',').collect();
                    let stats = csv_stats_comment(col_names, &data_rows);
                    if stats.is_empty() {
                        push_truncated_str(out, s, max_len);
                    } else {
                        let s_chars = s.chars().count();
                        if s_chars + 1 + stats.chars().count() > max_len {
                            let mut combined = String::with_capacity(s.len() + 1 + stats.len());
                            combined.push_str(s);
                            combined.push('\n');
                            combined.push_str(&stats);
                            push_truncated_str(out, &combined, max_len);
                        } else {
                            out.push_str(s);
                            out.push('\n');
                            out.push_str(&stats);
                        }
                    }
                    return;
                }
            }
        }
        let start_len = out.len();
        let mut chars_written = 0usize;
        let mut truncated = false;
        'lines: for ln in s.lines() {
            if chars_written + 3 > max_len {
                truncated = true;
                break;
            }
            out.push_str("\n  ");
            chars_written += 3;
            for ch in ln.chars() {
                let add = if ch == '|' { 2 } else { 1 };
                if chars_written + add > max_len {
                    truncated = true;
                    break 'lines;
                }
                if ch == '|' {
                    out.push_str("\\|");
                } else {
                    out.push(ch);
                }
                chars_written += add;
            }
        }
        if truncated {
            let keep = max_len.saturating_sub(3);
            let tail = &out[start_len..];
            let cut = tail
                .char_indices()
                .nth(keep)
                .map_or(out.len(), |(idx, _)| start_len + idx);
            out.truncate(cut);
            out.push_str("...");
        }
        return;
    }
    push_escaped_aaak_value(out, s, max_len);
}

fn csv_stats_comment(col_names: Vec<&str>, data_rows: &[&str]) -> String {
    use std::fmt::Write as _;
    let n = col_names.len();
    let mut rows: Vec<Vec<&str>> = Vec::with_capacity(data_rows.len());
    for r in data_rows {
        let mut cols = Vec::with_capacity(n);
        cols.extend(r.split(','));
        if cols.len() == n {
            rows.push(cols);
        }
    }
    if rows.is_empty() {
        return String::new();
    }
    let mut numeric_peaks: Vec<(usize, f64, usize)> = Vec::new();
    let mut is_numeric = vec![false; n];
    for (ci, flag) in is_numeric.iter_mut().enumerate() {
        let mut all_ok = true;
        let mut peak_val = f64::NEG_INFINITY;
        let mut peak_row_idx = 0usize;
        let mut saw_non_nan = false;
        for (ri, r) in rows.iter().enumerate() {
            let Ok(v) = r[ci].parse::<f64>() else {
                all_ok = false;
                break;
            };
            if !saw_non_nan || v > peak_val {
                peak_val = v;
                peak_row_idx = ri;
                saw_non_nan = true;
            }
        }
        if all_ok {
            *flag = true;
            numeric_peaks.push((ci, peak_val, peak_row_idx));
        }
    }
    if numeric_peaks.is_empty() {
        return String::new();
    }
    let mut out = String::from("# peak:");
    for (ci, peak_val, peak_row_idx) in numeric_peaks {
        let peak_row = &rows[peak_row_idx];
        let _ = write!(out, " {}={peak_val}(", col_names[ci]);
        let mut first_label = true;
        for (lc, &num) in is_numeric.iter().enumerate() {
            if !num {
                if !first_label {
                    out.push(',');
                }
                out.push_str(peak_row[lc]);
                first_label = false;
            }
        }
        out.push(')');
    }
    out
}

fn push_formatted_tool_args(out: &mut String, args_str: &str) {
    use std::fmt::Write as _;
    let s = args_str.trim();
    if s.is_empty() || s == "{}" {
        return;
    }
    let Ok(obj) = serde_json::from_str::<Value>(s) else {
        push_escaped_aaak_value(out, s, 400);
        return;
    };
    let Some(map) = obj.as_object() else {
        push_escaped_aaak_value(out, s, 400);
        return;
    };
    for (idx, (k, v)) in map.iter().enumerate() {
        if idx > 0 {
            out.push(';');
        }
        out.push_str(k);
        out.push('=');
        match v {
            Value::Array(a) => {
                out.push('[');
                for (i, item) in a.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    let _ = write!(out, "{item}");
                }
                out.push(']');
            }
            Value::Object(_) => {
                if let Ok(s) = serde_json::to_string(v) {
                    out.push_str(&s);
                }
            }
            Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Value::Null => out.push_str("null"),
            _ => {
                let _ = write!(out, "{v}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai::FunctionCall;

    #[test]
    fn passthrough_aaak_context_preserves_existing_block() {
        let msg = ChatMessage::text("user", "[AAAK CTX]\nUSR: rate limits 3000 RPM\n[/AAAK CTX]");
        let out = passthrough_aaak_context(&[msg]);
        assert!(out.contains("rate limits 3000 RPM"));
    }

    #[test]
    fn encode_tool_round_flattens_json() {
        let tc = ToolCall {
            id: "1".into(),
            kind: "function".into(),
            function: FunctionCall {
                name: "get_config".into(),
                arguments: "{}".into(),
            },
        };
        let tool_msg = ChatMessage {
            role: "tool".into(),
            content: Some(MessageContent::Text(
                r#"{"pool_size":10,"timeout_ms":8500}"#.into(),
            )),
            tool_calls: None,
            tool_call_id: Some("1".into()),
            name: Some("get_config".into()),
            refusal: None,
            provider_blocks: None,
        };
        let mut id_to_name = std::collections::HashMap::new();
        id_to_name.insert("1".into(), "get_config".into());
        let out = AaakCompressor::encode_tool_round(&[tc], &[tool_msg], &id_to_name);
        assert!(out.starts_with("[AT]"));
        assert!(out.contains("pool_size=10"));
        assert!(out.contains("timeout_ms=8500"));
    }
}

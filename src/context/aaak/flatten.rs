use super::*;

impl<'a> FlattenSink<'a> {
    pub(super) fn new(out: &'a mut String, max_len: usize) -> Self {
        let start_len = out.len();
        Self {
            out,
            start_len,
            max_len,
            chars_written: 0,
            truncated: false,
        }
    }

    pub(super) fn push_line_str(&mut self, s: &str) {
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

    pub(super) fn finish(self) {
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

pub(super) fn flatten_dict_into(
    d: &serde_json::Map<String, Value>,
    prefix: &str,
    sink: &mut FlattenSink<'_>,
) {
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

pub(super) fn flatten_list_into(arr: &[Value], prefix: &str, sink: &mut FlattenSink<'_>) {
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

pub(super) fn push_truncated_str(out: &mut String, s: &str, max_len: usize) {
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

pub(super) fn push_formatted_tool_result(out: &mut String, raw: &str, max_len: usize) {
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

pub(super) fn csv_stats_comment(col_names: Vec<&str>, data_rows: &[&str]) -> String {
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

pub(super) fn push_formatted_tool_args(out: &mut String, args_str: &str) {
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

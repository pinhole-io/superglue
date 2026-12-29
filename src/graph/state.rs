//! JSON state paths and `{path}` templates.

use serde_json::Value;

use super::GraphError;

/// Read `path` from a JSON object. An empty path returns `value` itself.
pub(crate) fn lookup<'a>(value: &'a Value, path: &str) -> Result<&'a Value, GraphError> {
    if path.is_empty() {
        return Ok(value);
    }
    let mut current = value;
    for segment in path.split('.') {
        if segment.is_empty() {
            return Err(GraphError::MissingKey(path.to_string()));
        }
        let Value::Object(map) = current else {
            return Err(GraphError::MissingKey(path.to_string()));
        };
        current = map
            .get(segment)
            .ok_or_else(|| GraphError::MissingKey(path.to_string()))?;
    }
    Ok(current)
}

/// Insert a string as text. Insert every other JSON value as compact JSON.
fn write_value(out: &mut String, value: &Value) {
    match value {
        Value::String(text) => out.push_str(text),
        other => {
            use std::fmt::Write;
            let _ = write!(out, "{other}");
        }
    }
}

/// Fill `{path}` placeholders from `state`.
///
/// `{{` and `}}` are literal braces. A missing path fails the fill.
pub(crate) fn render_template(template: &str, state: &Value) -> Result<String, GraphError> {
    let bytes = template.as_bytes();
    let Some(first) = memchr::memchr2(b'{', b'}', bytes) else {
        return Ok(template.to_string());
    };
    let mut out = String::with_capacity(template.len());
    out.push_str(&template[..first]);
    let mut index = first;
    while index < bytes.len() {
        match bytes[index] {
            b'{' if bytes.get(index + 1) == Some(&b'{') => {
                out.push('{');
                index += 2;
            }
            b'}' if bytes.get(index + 1) == Some(&b'}') => {
                out.push('}');
                index += 2;
            }
            b'{' => {
                let rest = &bytes[index + 1..];
                let Some(end) = memchr::memchr(b'}', rest) else {
                    return Err(GraphError::BadTemplate);
                };
                let path = &template[index + 1..index + 1 + end];
                let value = lookup(state, path.trim())?;
                write_value(&mut out, value);
                index += end + 2;
            }
            b'}' => {
                out.push('}');
                index += 1;
            }
            _ => {
                let next = memchr::memchr2(b'{', b'}', &bytes[index..])
                    .map_or(bytes.len(), |offset| index + offset);
                out.push_str(&template[index..next]);
                index = next;
            }
        }
    }
    Ok(out)
}

/// A node id or write key used inside a template path.
pub(crate) fn valid_key(key: &str) -> bool {
    !key.is_empty()
        && !key.contains(['.', '{', '}', ' '])
        && key.chars().all(|ch| ch.is_ascii_graphic())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    use crate::fixture::{Fixture as _, FixtureError as _};

    #[test]
    fn template_inserts_text_and_json() {
        let state = json!({"draft": "hello", "grade": {"pass": true}});
        let text = render_template("A {draft} B {grade.pass} C {{x}}", &state).or_fail();
        assert_eq!(text, "A hello B true C {x}");
    }

    #[test]
    fn missing_path_fails() {
        let error = render_template("{missing}", &json!({})).err_or_fail();
        assert!(matches!(error, GraphError::MissingKey(path) if path == "missing"));
    }
}

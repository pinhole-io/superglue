use super::types::{AnthropicBlockRef, AnthropicSourceRef};
use super::*;

pub(super) fn map_content_part(part: &ContentPart) -> Value {
    match part {
        ContentPart::Text { text } => json!({"type": "text", "text": text}),
        ContentPart::ImageUrl { image_url } => map_image_url(&image_url.url),
        ContentPart::File { file } => map_file_part(file),
        ContentPart::ImageRef { hash, .. } => json!({
            "type": "text",
            "text": format!("[unresolved image_ref: {hash}]")
        }),
        ContentPart::InputAudio { .. } => json!({
            "type": "text",
            "text": "[audio input not supported on anthropic adapter]"
        }),
    }
}

pub(super) fn map_image_url(url: &str) -> Value {
    if let Some(rest) = url.strip_prefix("data:")
        && let Some((media_type, data)) = rest.split_once(";base64,")
        && !media_type.is_empty()
    {
        return json!({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media_type,
                "data": data,
            }
        });
    }
    json!({
        "type": "image",
        "source": {
            "type": "url",
            "url": url,
        }
    })
}

pub(super) fn map_file_part(file: &FileContent) -> Value {
    if let Some(data) = &file.file_data {
        let media = infer_media_type(file.filename.as_deref());
        if media == "application/pdf" {
            json!({
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": media,
                    "data": data,
                }
            })
        } else {
            json!({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media,
                    "data": data,
                }
            })
        }
    } else if let Some(id) = &file.file_id {
        json!({
            "type": "text",
            "text": format!("[file_id: {id}]")
        })
    } else {
        json!({"type": "text", "text": "[empty file part]"})
    }
}

pub(super) fn infer_media_type(filename: Option<&str>) -> &'static str {
    match filename {
        Some(f) if f.ends_with(".pdf") => "application/pdf",
        Some(f) if f.ends_with(".png") => "image/png",
        Some(f) if f.ends_with(".jpg") || f.ends_with(".jpeg") => "image/jpeg",
        Some(f) if f.ends_with(".gif") => "image/gif",
        Some(f) if f.ends_with(".webp") => "image/webp",
        _ => "application/octet-stream",
    }
}

pub(super) fn apply_thinking_and_extra(
    body: &mut Value,
    options: &crate::chat::ChatOptions,
    max_tokens: u32,
) {
    if let Some(effort) = options.reasoning_effort.as_deref()
        && let Some(budget) =
            crate::chat::reasoning::anthropic_thinking_budget_tokens(effort, max_tokens)
    {
        body["thinking"] = json!({
            "type": "enabled",
            "budget_tokens": budget,
        });
    }
    if let Some(extra) = &options.extra_json {
        merge_extra_json(body, extra);
    }
}

pub(super) fn merge_extra_json(body: &mut Value, extra: &Value) {
    if let (Value::Object(body_map), Value::Object(extra_map)) = (body, extra) {
        for (k, v) in extra_map {
            body_map.insert(k.clone(), v.clone());
        }
    }
}

pub(in super::super) const EPHEMERAL_CACHE_CONTROL: CacheControlRef = CacheControlRef {
    kind: CACHE_CONTROL_EPHEMERAL,
};

pub(super) fn map_content_part_ref<'a>(part: &'a ContentPart) -> AnthropicBlockRef<'a> {
    match part {
        ContentPart::Text { text } => AnthropicBlockRef::Text {
            text: Cow::Borrowed(text),
        },
        ContentPart::ImageUrl { image_url } => map_image_url_ref(&image_url.url),
        ContentPart::File { file } => map_file_part_ref(file),
        ContentPart::ImageRef { hash, .. } => AnthropicBlockRef::Text {
            text: Cow::Owned(format!("[unresolved image_ref: {hash}]")),
        },
        ContentPart::InputAudio { .. } => AnthropicBlockRef::Text {
            text: Cow::Borrowed("[audio input not supported on anthropic adapter]"),
        },
    }
}

pub(super) fn map_image_url_ref<'a>(url: &'a str) -> AnthropicBlockRef<'a> {
    if let Some(rest) = url.strip_prefix("data:")
        && let Some((media_type, data)) = rest.split_once(";base64,")
        && !media_type.is_empty()
    {
        return AnthropicBlockRef::Image {
            source: AnthropicSourceRef::Base64 { media_type, data },
        };
    }
    AnthropicBlockRef::Image {
        source: AnthropicSourceRef::Url { url },
    }
}

pub(super) fn map_file_part_ref<'a>(file: &'a FileContent) -> AnthropicBlockRef<'a> {
    if let Some(data) = &file.file_data {
        let media_type = infer_media_type(file.filename.as_deref());
        let source = AnthropicSourceRef::Base64 { media_type, data };
        if media_type == "application/pdf" {
            AnthropicBlockRef::Document { source }
        } else {
            AnthropicBlockRef::Image { source }
        }
    } else if let Some(id) = &file.file_id {
        AnthropicBlockRef::Text {
            text: Cow::Owned(format!("[file_id: {id}]")),
        }
    } else {
        AnthropicBlockRef::Text {
            text: Cow::Borrowed("[empty file part]"),
        }
    }
}

/// Newer Anthropic models reject `temperature` / `top_p` / `top_k` entirely.
pub(super) fn anthropic_supports_sampling_params(model: &str) -> bool {
    let model = model.to_ascii_lowercase();
    if model.contains("sonnet-5") {
        return false;
    }
    if model.contains("opus-4-7") || model.contains("opus-4-8") {
        return false;
    }
    if model.contains("fable") {
        return false;
    }
    true
}

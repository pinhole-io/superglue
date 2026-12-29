use super::*;

#[test]
fn response_deserializes_usage_cost_aliases() {
    let raw = json!({
        "id": "chatcmpl-cost",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
            "cost": 0.0123
        }
    });
    let resp: superglue::openai::ChatCompletionResponse = serde_json::from_value(raw).or_fail();
    assert_eq!(resp.usage.as_ref().or_fail().cost, Some(0.0123));

    let alias = json!({
        "prompt_tokens": 1,
        "completion_tokens": 1,
        "total_tokens": 2,
        "total_cost": 0.04
    });
    let usage: superglue::openai::Usage = serde_json::from_value(alias).or_fail();
    assert_eq!(usage.cost, Some(0.04));
}

#[test]
fn response_deserializes_tool_call() {
    let raw = json!({
        "id": "chatcmpl-tool",
        "object": "chat.completion",
        "model": "gpt-5.4-nano-2026-03-17",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_xyz",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"location\":\"Paris\"}"}
                }]
            },
            "finish_reason": "tool_calls"
        }]
    });
    let resp: superglue::openai::ChatCompletionResponse = serde_json::from_value(raw).or_fail();
    let msg = &resp.choices[0].message;
    assert!(msg.content.is_none());
    let tcs = msg.tool_calls.as_ref().or_fail();
    assert_eq!(tcs.len(), 1);
    assert_eq!(tcs[0].id, "call_xyz");
    assert_eq!(tcs[0].function.name, "get_weather");
    assert!(tcs[0].function.arguments.contains("Paris"));
}

#[test]
fn response_missing_usage_is_none() {
    let raw = json!({
        "id": "chatcmpl-nousage",
        "object": "chat.completion",
        "model": "gpt-5.4-nano-2026-03-17",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "hi"},
            "finish_reason": "stop"
        }]
    });
    let resp: superglue::openai::ChatCompletionResponse = serde_json::from_value(raw).or_fail();
    assert!(resp.usage.is_none());
}

// ---------------------------------------------------------------------------
// ChatCompletionChunk — streaming deserialization
// ---------------------------------------------------------------------------

#[test]
fn chunk_content_delta_deserializes() {
    let raw = json!({
        "id": "chatcmpl-stream",
        "object": "chat.completion.chunk",
        "created": 1700000000u64,
        "model": "gpt-5.4-nano-2026-03-17-mini",
        "choices": [{
            "index": 0,
            "delta": {"role": "assistant", "content": "Hello"},
            "finish_reason": null
        }]
    });
    let chunk: ChatCompletionChunk = serde_json::from_value(raw).or_fail();
    assert_eq!(chunk.choices.len(), 1);
    assert_eq!(chunk.choices[0].delta.content.as_deref(), Some("Hello"));
    assert!(chunk.choices[0].finish_reason.is_none());
}

#[test]
fn chunk_final_with_finish_reason_and_usage() {
    let raw = json!({
        "id": "chatcmpl-stream",
        "object": "chat.completion.chunk",
        "created": 1700000000u64,
        "model": "gpt-5.4-nano-2026-03-17-mini",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 8, "completion_tokens": 12, "total_tokens": 20}
    });
    let chunk: ChatCompletionChunk = serde_json::from_value(raw).or_fail();
    assert_eq!(chunk.choices[0].finish_reason.as_deref(), Some("stop"));
    let u = chunk.usage.as_ref().or_fail();
    assert_eq!(u.total_tokens, 20);
}

#[test]
fn chunk_tool_call_delta_deserializes() {
    let raw = json!({
        "id": "chatcmpl-stream",
        "object": "chat.completion.chunk",
        "created": 1700000000u64,
        "model": "gpt-5.4-nano-2026-03-17-mini",
        "choices": [{
            "index": 0,
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_abc",
                    "type": "function",
                    "function": {"name": "echo", "arguments": "{\"x\":"}
                }]
            },
            "finish_reason": null
        }]
    });
    let chunk: ChatCompletionChunk = serde_json::from_value(raw).or_fail();
    let tcs = chunk.choices[0].delta.tool_calls.as_ref().or_fail();
    assert_eq!(tcs.len(), 1);
    assert_eq!(tcs[0].id.as_deref(), Some("call_abc"));
    assert_eq!(
        tcs[0].function.as_ref().or_fail().name.as_deref(),
        Some("echo")
    );
}

#[test]
fn chunk_empty_delta_deserializes() {
    let raw = json!({
        "id": "chatcmpl-stream",
        "object": "chat.completion.chunk",
        "created": 1700000000u64,
        "model": "gpt-5.4-nano-2026-03-17-mini",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
    });
    let chunk: ChatCompletionChunk = serde_json::from_value(raw).or_fail();
    assert!(chunk.choices[0].delta.content.is_none());
    assert!(chunk.choices[0].delta.role.is_none());
    assert!(chunk.choices[0].delta.tool_calls.is_none());
}

#[test]
fn chunk_reasoning_string_deserializes() {
    let raw = json!({
        "id": "chatcmpl-stream",
        "choices": [{
            "index": 0,
            "delta": {"reasoning": "plan the edit"},
            "finish_reason": null
        }]
    });
    let chunk: ChatCompletionChunk = serde_json::from_value(raw).or_fail();
    assert_eq!(
        chunk.choices[0].delta.reasoning_text().as_deref(),
        Some("plan the edit")
    );
}

#[test]
fn chunk_reasoning_content_deserializes() {
    let raw = json!({
        "id": "chatcmpl-stream",
        "choices": [{
            "index": 0,
            "delta": {"reasoning_content": "first thought"},
            "finish_reason": null
        }]
    });
    let chunk: ChatCompletionChunk = serde_json::from_value(raw).or_fail();
    assert_eq!(
        chunk.choices[0].delta.reasoning_text().as_deref(),
        Some("first thought")
    );
}

#[test]
fn chunk_reasoning_details_skips_encrypted() {
    let raw = json!({
        "id": "chatcmpl-stream",
        "choices": [{
            "index": 0,
            "delta": {
                "reasoning_details": [
                    {"type": "reasoning.encrypted", "data": "secret"},
                    {"type": "reasoning.text", "text": "visible plan"}
                ]
            },
            "finish_reason": null
        }]
    });
    let chunk: ChatCompletionChunk = serde_json::from_value(raw).or_fail();
    assert_eq!(
        chunk.choices[0].delta.reasoning_text().as_deref(),
        Some("visible plan")
    );
}

// ---------------------------------------------------------------------------
// ChatTool (from ToolSpec)
// ---------------------------------------------------------------------------

#[test]
fn chat_tool_from_spec_with_description() {
    use superglue::tools::ToolSpec;
    let spec = ToolSpec {
        name: "get_time".into(),
        description: Some("Returns the current UTC time.".into()),
        parameters_schema: json!({"type": "object", "properties": {}}),
        static_tool: false,
    };
    let tool = ChatTool::from(spec);
    let v = serde_json::to_value(&tool).or_fail();
    assert_eq!(v["type"], "function");
    assert_eq!(v["function"]["name"], "get_time");
    assert_eq!(
        v["function"]["description"],
        "Returns the current UTC time."
    );
    assert!(v["function"]["strict"].is_null() || v["function"].get("strict").is_none());
}

#[test]
fn chat_tool_from_spec_no_description_omitted() {
    use superglue::tools::ToolSpec;
    let spec = ToolSpec {
        name: "noop".into(),
        description: None,
        parameters_schema: json!({}),
        static_tool: false,
    };
    let tool = ChatTool::from(spec);
    let v = serde_json::to_value(&tool).or_fail();
    assert!(v["function"].get("description").is_none());
}

// ---------------------------------------------------------------------------
// ToolCall (in response)
// ---------------------------------------------------------------------------

#[test]
fn tool_call_round_trips() {
    let tc = ToolCall {
        id: "call_1".into(),
        kind: "function".into(),
        function: FunctionCall {
            name: "add".into(),
            arguments: "{\"a\":1,\"b\":2}".into(),
        },
    };
    let v = serde_json::to_value(&tc).or_fail();
    assert_eq!(v["id"], "call_1");
    assert_eq!(v["type"], "function");
    assert_eq!(v["function"]["name"], "add");

    let back: ToolCall = serde_json::from_value(v).or_fail();
    assert_eq!(back.id, "call_1");
    assert_eq!(back.function.arguments, "{\"a\":1,\"b\":2}");
}

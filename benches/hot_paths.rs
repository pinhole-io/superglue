use std::borrow::Cow;
use std::hint::black_box;
use std::ops::ControlFlow;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use serde::Deserialize;
use serde_json::{Value, json};
use superglue::chat::stream_tools::StreamingToolDispatch;
use superglue::chat::{ChatOptions, condense_chat_tool_round, parse_fast_chat_delta};
use superglue::content_quality::is_low_signal_web_text;
use superglue::fixture::Fixture as _;
use superglue::guardrails::{
    GuardrailHandler, GuardrailStage, PiiRedactGuardrail, SecretRedactGuardrail,
};
use superglue::http::sse::SseParser;
use superglue::openai::{
    ChatCompletionChunk, ChatMessage, DeltaMessage, FunctionCall, MessageContent, ReasoningTrace,
    StreamFunctionDelta, StreamToolCallDelta, ToolCall,
};
use superglue::providers::{
    ProviderCredentials, ProviderId, ProviderRequestContext, parse_model_ref, resolve_provider,
};
use superglue::tools::{ActiveToolSet, ToolMode, ToolSpec};

fn bench_sse_parser(c: &mut Criterion) {
    let mut group = c.benchmark_group("sse_parser");

    let small_chunks: Vec<String> = (0..200)
        .map(|i| {
            format!(
                "data: {{\"id\":\"chatcmpl-1\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"tok{i} \"}}}}]}}\n\n"
            )
        })
        .collect();

    group.bench_function("small_events_200", |b| {
        b.iter(|| {
            let mut parser = SseParser::new();
            let mut count = 0usize;
            for chunk in &small_chunks {
                count += parser.push_str(black_box(chunk)).or_fail().len();
            }
            black_box(count)
        });
    });

    // Large single SSE frame split into 512-byte chunks (~64 KB total).
    let payload = "x".repeat(64 * 1024);
    let large_frame = format!("data: {{\"payload\":\"{payload}\"}}\n\n");
    let split_chunks: Vec<&str> = large_frame
        .as_bytes()
        .chunks(512)
        .map(|bytes| std::str::from_utf8(bytes).or_fail())
        .collect();

    group.bench_function("split_large_frame_64kb", |b| {
        b.iter(|| {
            let mut parser = SseParser::new();
            let mut count = 0usize;
            for chunk in &split_chunks {
                count += parser.push_str(black_box(chunk)).or_fail().len();
            }
            black_box(count)
        });
    });

    let small_byte_chunks: Vec<&[u8]> = small_chunks.iter().map(String::as_bytes).collect();
    group.bench_function("push_bytes_with_small_events_200", |b| {
        b.iter(|| {
            let mut parser = SseParser::new();
            let mut count = 0usize;
            for chunk in &small_byte_chunks {
                parser
                    .push_bytes_with(black_box(chunk), |_event| {
                        count += 1;
                        Ok::<_, std::convert::Infallible>(ControlFlow::Continue(()))
                    })
                    .or_fail();
            }
            black_box(count)
        });
    });

    let joined_bytes: Vec<u8> = small_chunks
        .iter()
        .flat_map(|s| s.as_bytes().iter().copied())
        .collect();
    let partial_chunks: Vec<&[u8]> = joined_bytes.chunks(64).collect();
    group.bench_function("partial_chunks_read_cursor_200", |b| {
        b.iter(|| {
            let mut parser = SseParser::new();
            let mut count = 0usize;
            for chunk in &partial_chunks {
                parser
                    .push_bytes_with(black_box(chunk), |_event| {
                        count += 1;
                        Ok::<_, std::convert::Infallible>(ControlFlow::Continue(()))
                    })
                    .or_fail();
            }
            black_box(count)
        });
    });

    group.finish();
}

#[derive(Deserialize)]
struct FastResponsesDelta<'a> {
    #[serde(borrow)]
    delta: Option<Cow<'a, str>>,
}

fn responses_text_delta_bytes() -> Vec<u8> {
    let mut out = Vec::new();
    for i in 0..200 {
        out.extend_from_slice(
            format!(
                "event: response.output_text.delta\ndata: {{\"type\":\"response.output_text.delta\",\"delta\":\"tok{i} \"}}\n\n"
            )
            .as_bytes(),
        );
    }
    out
}

fn bench_responses_sse_text_delta(c: &mut Criterion) {
    let bytes = responses_text_delta_bytes();
    let chunks: Vec<&[u8]> = bytes.chunks(512).collect();

    c.bench_function("responses_sse_text_delta_200", |b| {
        b.iter(|| {
            let mut parser = SseParser::new();
            let mut content = String::new();
            for chunk in &chunks {
                parser
                    .push_bytes_with(black_box(chunk), |event| {
                        if let Ok(parsed) =
                            serde_json::from_str::<FastResponsesDelta<'_>>(event.data.as_ref())
                            && let Some(delta) = parsed.delta
                        {
                            content.push_str(&delta);
                        }
                        Ok::<_, std::convert::Infallible>(ControlFlow::Continue(()))
                    })
                    .or_fail();
            }
            black_box(content.len())
        });
    });
}

fn bench_streaming_tool_dispatch(c: &mut Criterion) {
    let body = "a".repeat(32 * 1024);
    let full_args = format!("{{\"path\":\"src/big.rs\",\"content\":\"{body}\"}}");
    let chunk_strs: Vec<String> = full_args
        .as_bytes()
        .chunks(64)
        .map(|b| std::str::from_utf8(b).or_fail().to_string())
        .collect();
    let deltas: Vec<Vec<StreamToolCallDelta>> = chunk_strs
        .into_iter()
        .enumerate()
        .map(|(idx, arg)| {
            vec![StreamToolCallDelta {
                index: 0,
                id: (idx == 0).then(|| "call_1".to_string()),
                kind: (idx == 0).then(|| "function".to_string()),
                function: Some(StreamFunctionDelta {
                    name: (idx == 0).then(|| "write_file".to_string()),
                    arguments: Some(arg),
                }),
            }]
        })
        .collect();

    c.bench_function("streaming_tool_dispatch_32kb", |b| {
        b.iter(|| {
            let mut dispatch = StreamingToolDispatch::new();
            let mut ready = 0usize;
            for batch in &deltas {
                ready += dispatch.push_deltas(black_box(batch)).len();
            }
            ready += dispatch.drain_at_round_end().len();
            black_box(ready)
        });
    });
}

fn bench_reasoning_trace(c: &mut Criterion) {
    let deltas: Vec<DeltaMessage> = (0..300)
        .map(|i| DeltaMessage {
            reasoning_details: Some(vec![json!({
                "type": "reasoning.text",
                "id": "r0",
                "text": format!("step {i} thinking about ownership and concurrency; "),
            })]),
            ..DeltaMessage::default()
        })
        .collect();

    c.bench_function("reasoning_trace_merge_detail_300", |b| {
        b.iter(|| {
            let mut trace = ReasoningTrace::default();
            for delta in &deltas {
                trace.observe_delta(black_box(delta));
            }
            black_box(trace.to_provider_blocks())
        });
    });
}

fn large_history_messages() -> Vec<ChatMessage> {
    let mut msgs = Vec::with_capacity(64);
    msgs.push(ChatMessage::text("system", "You are a systems engineer."));
    let big_body = "line of code and telemetry data; ".repeat(600);
    for i in 0..20 {
        msgs.push(ChatMessage::text("user", format!("Turn {i}: inspect file")));
        msgs.push(ChatMessage {
            role: "assistant".into(),
            content: None,
            tool_calls: Some(vec![ToolCall {
                id: format!("call_{i}"),
                kind: "function".into(),
                function: FunctionCall {
                    name: "read_file".into(),
                    arguments: format!(r#"{{"path":"src/mod_{i}.rs"}}"#),
                },
            }]),
            tool_call_id: None,
            name: None,
            refusal: None,
            provider_blocks: None,
        });
        msgs.push(ChatMessage {
            role: "tool".into(),
            content: Some(MessageContent::Text(big_body.clone())),
            tool_calls: None,
            tool_call_id: Some(format!("call_{i}")),
            name: Some("read_file".into()),
            refusal: None,
            provider_blocks: None,
        });
    }
    msgs.push(ChatMessage {
        role: "assistant".into(),
        content: None,
        tool_calls: Some(vec![ToolCall {
            id: "call_last".into(),
            kind: "function".into(),
            function: FunctionCall {
                name: "ping".into(),
                arguments: "{}".into(),
            },
        }]),
        tool_call_id: None,
        name: None,
        refusal: None,
        provider_blocks: None,
    });
    msgs.push(ChatMessage {
        role: "tool".into(),
        content: Some(MessageContent::Text(r#"{"ok":true}"#.into())),
        tool_calls: None,
        tool_call_id: Some("call_last".into()),
        name: Some("ping".into()),
        refusal: None,
        provider_blocks: None,
    });
    msgs
}

fn bench_condense_chat_tool_round(c: &mut Criterion) {
    c.bench_function("condense_chat_tool_round_long_history", |b| {
        b.iter_batched(
            large_history_messages,
            |mut messages| {
                condense_chat_tool_round(&mut messages, false, None, None);
                black_box(messages.len())
            },
            BatchSize::SmallInput,
        );
    });
}

fn bench_guardrails_and_content_quality(c: &mut Criterion) {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .or_fail();
    let clean_text =
        "The server handled 1024 requests smoothly without leaks or errors. ".repeat(400);
    let dirty_text =
        format!("{clean_text} key=sk-abcdefghijklmnopqrstuvwxyz123456 email=user@example.com");

    let secret = SecretRedactGuardrail::new();
    let pii = PiiRedactGuardrail::new();

    let mut group = c.benchmark_group("guardrails");
    group.bench_function("secret_redact_clean_25kb", |b| {
        b.iter(|| rt.block_on(secret.check(GuardrailStage::Output, black_box(&clean_text))));
    });
    group.bench_function("secret_redact_match_25kb", |b| {
        b.iter(|| rt.block_on(secret.check(GuardrailStage::Output, black_box(&dirty_text))));
    });
    group.bench_function("pii_redact_clean_25kb", |b| {
        b.iter(|| rt.block_on(pii.check(GuardrailStage::Output, black_box(&clean_text))));
    });
    group.bench_function("guardrail_construct_secret_and_pii", |b| {
        b.iter(|| {
            let s = SecretRedactGuardrail::new();
            let p = PiiRedactGuardrail::new();
            black_box((s, p))
        });
    });
    group.finish();

    c.bench_function("content_quality_clean_25kb", |b| {
        b.iter(|| is_low_signal_web_text(black_box(&clean_text)));
    });
}

fn bench_wave3_json_and_stream_paths(c: &mut Criterion) {
    let chat_events: Vec<String> = (0..200)
        .map(|i| {
            format!(
                "{{\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"gpt-4o\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"tok{i} \"}},\"finish_reason\":null}}],\"usage\":null}}"
            )
        })
        .collect();

    let mut sse_group = c.benchmark_group("chat_sse_delta");
    sse_group.bench_function("fast_borrowed_200", |b| {
        b.iter(|| {
            let mut content = String::with_capacity(512);
            for data in &chat_events {
                if let Some(delta) = parse_fast_chat_delta(black_box(data)) {
                    content.push_str(&delta);
                }
            }
            black_box(content)
        });
    });
    sse_group.bench_function("full_chunk_deserialize_200", |b| {
        b.iter(|| {
            let mut content = String::new();
            for data in &chat_events {
                let chunk: ChatCompletionChunk = serde_json::from_str(black_box(data)).or_fail();
                for choice in &chunk.choices {
                    if let Some(delta) = &choice.delta.content {
                        content.push_str(delta);
                    }
                }
            }
            black_box(content)
        });
    });
    sse_group.finish();

    let model_ref = parse_model_ref("openai:gpt-4o");
    let provider = resolve_provider(&model_ref).or_fail();
    let sample_resp = serde_json::to_vec(&json!({
        "id": "chatcmpl-resp",
        "object": "chat.completion",
        "created": 1_700_000_000_u64,
        "model": "gpt-4o",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "Here is the detailed analysis of the system and its modules. ".repeat(20),
                "reasoning_content": "Checked all modules."
            },
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 1200, "completion_tokens": 300, "total_tokens": 1500}
    }))
    .or_fail();

    let mut parse_group = c.benchmark_group("chat_response_parse");
    parse_group.bench_function("single_pass_bytes", |b| {
        b.iter(|| {
            provider
                .parse_chat_response_bytes(black_box(&sample_resp))
                .or_fail()
        });
    });
    parse_group.bench_function("double_parse_value", |b| {
        b.iter(|| {
            let val: Value = serde_json::from_slice(black_box(&sample_resp)).or_fail();
            provider.parse_chat_response(&val).or_fail()
        });
    });
    parse_group.finish();

    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::OpenAi, "sk-bench");
    let specs: Vec<ToolSpec> = (0..20)
        .map(|i| ToolSpec {
            name: format!("tool_{i}"),
            description: Some(format!("Tool number {i} for file and network inspection.")),
            parameters_schema: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "limit": {"type": "integer"},
                    "recursive": {"type": "boolean"}
                },
                "required": ["path"]
            }),
            static_tool: false,
        })
        .collect();
    let active = ActiveToolSet::new(specs, ToolMode::Standard);
    let messages = [
        ChatMessage::text("system", "You are a systems engineer."),
        ChatMessage::text("user", "Inspect the repository."),
    ];
    let options = ChatOptions::default();
    let ctx_raw = ProviderRequestContext {
        model_ref: &model_ref,
        credentials: &creds,
        messages: &messages,
        tools: active.specs_for_llm(),
        chat_tools: active.chat_tools_for_llm(),
        chat_tools_raw: active.chat_tools_raw_for_llm(),
        stream: true,
        options: &options,
    };
    let ctx_slice = ProviderRequestContext {
        chat_tools_raw: None,
        ..ctx_raw
    };

    let mut req_group = c.benchmark_group("chat_request_tools_20");
    req_group.bench_function("cached_raw_value", |b| {
        b.iter(|| provider.build_chat_request_bytes(black_box(&ctx_raw)));
    });
    req_group.bench_function("serialize_slice", |b| {
        b.iter(|| provider.build_chat_request_bytes(black_box(&ctx_slice)));
    });
    req_group.finish();
}

criterion_group!(
    benches,
    bench_sse_parser,
    bench_responses_sse_text_delta,
    bench_streaming_tool_dispatch,
    bench_reasoning_trace,
    bench_condense_chat_tool_round,
    bench_guardrails_and_content_quality,
    bench_wave3_json_and_stream_paths,
);
criterion_main!(benches);

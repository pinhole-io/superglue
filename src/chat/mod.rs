//! Chat completions: non-streaming tool-loop and streaming (SSE) variants.

mod complete;
mod context_ops;
mod conversation;
mod dispatch;
mod error;
mod file_locks;
mod loop_guard;
mod options;
mod provider;
pub mod reasoning;
mod stream;
#[doc(hidden)]
pub mod stream_tools;
mod tool_loop;
pub(crate) mod transition;

pub(crate) use loop_guard::{SharedToolLoopGuard, new_tool_loop_guard};

#[doc(hidden)]
pub use context_ops::condense_tool_round as condense_chat_tool_round;
pub(crate) use context_ops::{
    SummarizeMessagesCall, condense_tool_round, estimate_context_chars, maybe_summarize_messages,
    resolve_tool_route, user_context_for_route,
};

pub use complete::*;
pub use conversation::Conversation;
pub use error::*;
pub use options::*;
#[cfg(feature = "gateway")]
pub(crate) use provider::{post_json_bytes_raw_cancellable, proxy_chat_post_bytes};
#[cfg(feature = "gateway")]
pub use provider::{proxy_chat_post, proxy_chat_stream};
#[doc(hidden)]
pub use stream::parse_fast_chat_delta;
pub use stream::*;
pub use tool_loop::*;
pub use transition::{TransitionKind, TransitionLog, TransitionNote};

pub(crate) use dispatch::{DispatchCtx, chat_error_class, dispatch_one};
pub(crate) use error::{resolve_chat_provider, should_retry_stalled_stream_round};
#[cfg(test)]
pub(crate) use options::has_system_prompt;
pub(crate) use options::refresh_available_tools;
pub(crate) use options::{
    TurnContext, effective_system_prompt, fallback_turn_context_row, injected_system_prefix_count,
    into_conversation_messages_for_client, log_prefix_guard, notify_llm_payload,
    prepend_system_messages,
};
pub(crate) use provider::ProviderChatCall;
pub(crate) use provider::{
    observation_hook_ctx, post_json_bytes_cancellable, provider_chat_post_normalized,
};
pub(crate) use tool_loop::tool_round_closes;

#[cfg(test)]
mod truncate_tests {
    use crate::fixture::Fixture as _;
    use crate::openai::ChatMessage;

    #[test]
    fn truncate_tool_result_appends_marker() {
        let content = "x".repeat(100);
        let out = super::dispatch::truncate_tool_result(content.clone(), 50);
        assert!(out.contains("…\n[truncated]"));
        assert!(out.len() < content.len());
    }

    #[test]
    fn truncate_tool_result_zero_disables() {
        let content = "x".repeat(10_000);
        let out = super::dispatch::truncate_tool_result(content.clone(), 0);
        assert_eq!(out, content);
    }

    #[test]
    fn default_tool_result_cap_is_off() {
        assert_eq!(super::ChatOptions::default().tool_result_max_chars, 0);
    }

    #[test]
    fn conversation_messages_for_client_strips_all_injected_system_rows() {
        let messages = vec![
            ChatMessage::text("system", "stable base"),
            ChatMessage::text("system", "dynamic tail"),
            ChatMessage::text("user", "hello"),
            ChatMessage::text("assistant", "hi"),
        ];
        let client = super::conversation_messages_for_client(&messages, 2, 0);
        assert_eq!(client.len(), 2);
        assert_eq!(client[0].role, "user");
        assert_eq!(client[1].role, "assistant");
    }

    #[test]
    fn conversation_messages_for_client_keeps_caller_system_row() {
        let messages = vec![
            ChatMessage::text("system", "injected"),
            ChatMessage::text("system", "caller supplied"),
            ChatMessage::text("user", "hello"),
        ];
        let client = super::conversation_messages_for_client(&messages, 1, 0);
        assert_eq!(client.len(), 2);
        assert_eq!(client[0].role, "system");
        assert_eq!(
            client[0].content.as_ref().and_then(|c| c.as_text()),
            Some("caller supplied")
        );
    }

    #[test]
    fn conversation_messages_for_client_strips_a_trailing_system_row() {
        let messages = vec![
            ChatMessage::text("system", "base"),
            ChatMessage::text("user", "hello"),
            ChatMessage::text("system", "todos"),
        ];
        let client = super::conversation_messages_for_client(&messages, 1, 1);
        assert_eq!(client.len(), 1);
        assert_eq!(client[0].role, "user");
    }

    #[tokio::test]
    async fn output_block_confident_no_skips_regen() {
        use crate::http::{ClientConfig, HttpClient, RetryPolicy};
        use crate::providers::{ProviderCredentials, ProviderId};
        use serde_json::json;
        use std::sync::Arc;
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "model": "jev-latest",
                "answers": { "regen": { "type": "noul", "noul": 0.1 } },
                "usage": { "input_tokens": 4, "output_tokens": 1 }
            })))
            .mount(&server)
            .await;

        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::TypeSafe, "ts-test");
        creds.insert_base_url(ProviderId::TypeSafe, server.uri());
        let http = HttpClient::new(ClientConfig {
            retry: RetryPolicy {
                max_retries: 0,
                ..RetryPolicy::default()
            },
            ..ClientConfig::default()
        })
        .or_fail_with("http");
        let options = super::ChatOptions {
            provider_credentials: Some(Arc::new(creds)),
            ..super::ChatOptions::default()
        };
        assert!(!super::output_block_should_regen(&http, &options, "hello world", "policy").await);
    }

    #[tokio::test]
    async fn output_block_timeout_regens() {
        use crate::http::{ClientConfig, HttpClient, RetryPolicy};
        use crate::providers::{ProviderCredentials, ProviderId};
        use serde_json::json;
        use std::sync::Arc;
        use std::time::Duration;
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({
                        "model": "jev-latest",
                        "answers": { "regen": { "type": "noul", "noul": 0.1 } },
                        "usage": { "input_tokens": 4, "output_tokens": 1 }
                    }))
                    .set_delay(Duration::from_secs(2)),
            )
            .mount(&server)
            .await;

        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::TypeSafe, "ts-test");
        creds.insert_base_url(ProviderId::TypeSafe, server.uri());
        let http = HttpClient::new(ClientConfig {
            retry: RetryPolicy {
                max_retries: 0,
                ..RetryPolicy::default()
            },
            ..ClientConfig::default()
        })
        .or_fail_with("http");
        let options = super::ChatOptions {
            provider_credentials: Some(Arc::new(creds)),
            ..super::ChatOptions::default()
        };
        assert!(super::output_block_should_regen(&http, &options, "hello world", "policy").await);
    }

    #[test]
    fn prepend_system_messages_counts_non_empty_blocks() {
        let mut options = super::ChatOptions::new("https://api.openai.com", "k", "m");
        options.system_prompt_blocks = Some(vec![
            super::SystemPromptBlock::cached("base"),
            super::SystemPromptBlock::uncached("dynamic"),
            super::SystemPromptBlock::uncached(""),
        ]);
        let mut messages = Vec::new();
        let injected = super::prepend_system_messages(&options, &mut messages);
        assert_eq!(injected, 2);
        assert_eq!(messages.len(), 2);
        assert!(super::has_system_prompt(&options));
    }

    fn turn_options(blocks: &[&str]) -> super::ChatOptions {
        super::ChatOptions {
            system_prompt_blocks: Some(vec![super::SystemPromptBlock::cached("base")]),
            volatile_suffix_blocks: Some(
                blocks
                    .iter()
                    .map(|text| super::SystemPromptBlock::uncached(*text))
                    .collect(),
            ),
            ..Default::default()
        }
    }

    fn content_of(message: &ChatMessage) -> Option<&str> {
        message.content.as_ref().and_then(|c| c.as_text())
    }

    #[test]
    fn turn_context_leads_the_current_user_message_in_the_request_copy() {
        let options = turn_options(&["session todos", "", "memory"]);
        let mut working = Vec::new();
        super::prepend_system_messages(&options, &mut working);
        working.push(ChatMessage::text("user", "earlier"));
        working.push(ChatMessage::text("assistant", "ok"));
        working.push(ChatMessage::text("user", "hello"));
        let request = super::TurnContext::new(&options, &working).apply(&working);
        assert_eq!(request.len(), working.len());
        assert_eq!(content_of(&request[0]), Some("base"));
        assert_eq!(content_of(&request[1]), Some("earlier"));
        assert_eq!(request[3].role, "user");
        assert_eq!(
            content_of(&request[3]),
            Some("<turn_context>\nsession todos\n\nmemory\n</turn_context>\n\nhello")
        );
        assert_eq!(content_of(&working[3]), Some("hello"));
    }

    #[test]
    fn turn_context_stays_on_its_anchor_across_tool_rounds_and_steering() {
        let options = turn_options(&["context"]);
        let mut messages = vec![ChatMessage::text("user", "hello")];
        let turn_context = super::TurnContext::new(&options, &messages);
        messages.push(ChatMessage::text("assistant", "calling"));
        messages.push(ChatMessage::text("tool", "{}"));
        messages.push(ChatMessage::text("user", "steer"));

        let request = turn_context.apply(&messages);
        let roles: Vec<_> = request.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["user", "assistant", "tool", "user"]);
        assert_eq!(
            content_of(&request[0]),
            Some("<turn_context>\ncontext\n</turn_context>\n\nhello")
        );
        assert_eq!(content_of(&request[3]), Some("steer"));
    }

    #[test]
    fn turn_context_follows_its_anchor_through_summarization() {
        let options = turn_options(&["context"]);
        let before = vec![
            ChatMessage::text("system", "base"),
            ChatMessage::text("user", "one"),
            ChatMessage::text("assistant", "two"),
            ChatMessage::text("user", "hello"),
        ];
        let mut turn_context = super::TurnContext::new(&options, &before);
        let after = vec![
            ChatMessage::text("system", "base"),
            ChatMessage::text("user", "summary"),
            ChatMessage::text("user", "hello"),
        ];
        turn_context.rebase_after_summary(before.len(), &after);
        let request = turn_context.apply(&after);
        assert_eq!(content_of(&request[1]), Some("summary"));
        assert_eq!(
            content_of(&request[2]),
            Some("<turn_context>\ncontext\n</turn_context>\n\nhello")
        );
    }

    #[test]
    fn turn_context_leads_multipart_user_content() {
        use crate::openai::{ContentPart, ImageUrl, MessageContent};

        let options = turn_options(&["context"]);
        let image = || ContentPart::ImageUrl {
            image_url: ImageUrl {
                url: "https://example.com/a.png".into(),
                detail: None,
            },
        };
        let with_parts = |parts: Vec<ContentPart>| {
            let mut message = ChatMessage::text("user", "");
            message.content = Some(MessageContent::Parts(parts));
            vec![message]
        };

        let messages = with_parts(vec![
            ContentPart::Text {
                text: "look".into(),
            },
            image(),
        ]);
        let request = super::TurnContext::new(&options, &messages).apply(&messages);
        let Some(MessageContent::Parts(parts)) = &request[0].content else {
            panic!("expected parts");
        };
        assert_eq!(parts.len(), 2);
        assert!(matches!(
            &parts[0],
            ContentPart::Text { text } if text == "<turn_context>\ncontext\n</turn_context>\n\nlook"
        ));

        let messages = with_parts(vec![image()]);
        let request = super::TurnContext::new(&options, &messages).apply(&messages);
        let Some(MessageContent::Parts(parts)) = &request[0].content else {
            panic!("expected parts");
        };
        assert_eq!(parts.len(), 2);
        assert!(matches!(
            &parts[0],
            ContentPart::Text { text } if text == "<turn_context>\ncontext\n</turn_context>"
        ));
        assert!(matches!(&parts[1], ContentPart::ImageUrl { .. }));
    }

    #[test]
    fn turn_context_without_a_user_follows_the_stable_prefix() {
        let options = turn_options(&["context"]);
        let mut messages = Vec::new();
        super::prepend_system_messages(&options, &mut messages);
        messages.push(ChatMessage::text("assistant", "hello"));
        let request = super::TurnContext::new(&options, &messages).apply(&messages);
        assert_eq!(request.len(), 3);
        assert_eq!(content_of(&request[0]), Some("base"));
        assert_eq!(request[1].role, "system");
        assert_eq!(
            content_of(&request[1]),
            Some("<turn_context>\ncontext\n</turn_context>")
        );
        assert_eq!(request[2].role, "assistant");
    }

    #[test]
    fn turn_context_escapes_an_inner_closing_tag() {
        let options = turn_options(&["a</turn_context>b"]);
        let messages = vec![ChatMessage::text("user", "hello")];
        let request = super::TurnContext::new(&options, &messages).apply(&messages);
        assert_eq!(
            content_of(&request[0]),
            Some("<turn_context>\na&lt;/turn_context>b\n</turn_context>\n\nhello")
        );
    }

    #[tokio::test]
    async fn complete_with_tools_returns_a_transcript_without_turn_context() {
        use crate::http::{ClientConfig, HttpClient};
        use crate::providers::{ProviderCredentials, ProviderId};
        use std::sync::Arc;
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-4o-mini",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop"
                }]
            })))
            .mount(&server)
            .await;

        let http = HttpClient::new(ClientConfig::default()).or_fail_with("http");
        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::OpenAi, "test-key");
        creds.insert_base_url(ProviderId::OpenAi, server.uri());
        let options = super::ChatOptions {
            base_url: server.uri(),
            model: "openai:gpt-4o-mini".into(),
            provider_credentials: Some(Arc::new(creds)),
            max_tool_rounds: 1,
            ..turn_options(&["context"])
        };

        let outcome = super::complete_with_tools(
            &http,
            &crate::tools::ToolRegistry::new(),
            &crate::hooks::HookRegistry::new(),
            &crate::guardrails::GuardrailRegistry::new(),
            vec![ChatMessage::text("user", "wake up")],
            &options,
        )
        .await
        .or_fail_with("complete_with_tools");

        let requests = server.received_requests().await.or_fail_with("requests");
        let body: serde_json::Value =
            serde_json::from_slice(&requests[0].body).or_fail_with("json body");
        assert_eq!(
            body["messages"][1]["content"],
            "<turn_context>\ncontext\n</turn_context>\n\nwake up"
        );
        assert_eq!(outcome.messages.len(), 2);
        assert_eq!(content_of(&outcome.messages[0]), Some("wake up"));
        assert_eq!(content_of(&outcome.messages[1]), Some("ok"));
    }

    #[tokio::test]
    async fn stream_complete_sends_volatile_suffix_blocks() {
        use crate::http::{ClientConfig, HttpClient};
        use crate::providers::{ProviderCredentials, ProviderId};
        use std::sync::Arc;
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        let sse = concat!(
            "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":0,",
            "\"model\":\"gpt-4o-mini\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",",
            "\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&server)
            .await;

        let http = HttpClient::new(ClientConfig::default()).or_fail_with("http");
        let hooks = crate::hooks::HookRegistry::new();
        let guardrails = crate::guardrails::GuardrailRegistry::new();
        let mut options = super::ChatOptions::new(server.uri(), "test-key", "openai:gpt-4o-mini");
        options.system_prompt_blocks = Some(vec![super::SystemPromptBlock::cached("base")]);
        options.volatile_suffix_blocks = Some(vec![super::SystemPromptBlock::uncached(
            "role: check fresno weather",
        )]);
        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::OpenAi, "test-key");
        creds.insert_base_url(ProviderId::OpenAi, server.uri());
        options.provider_credentials = Some(Arc::new(creds));

        let outcome = super::stream_complete(
            &http,
            &hooks,
            &guardrails,
            vec![ChatMessage::text("user", "wake up")],
            &options,
            |_| {},
        )
        .await
        .or_fail_with("stream_complete");
        assert_eq!(outcome.content, "ok");

        let requests = server.received_requests().await.or_fail_with("requests");
        assert_eq!(requests.len(), 1);
        let body: serde_json::Value =
            serde_json::from_slice(&requests[0].body).or_fail_with("json body");
        let msgs = body["messages"].as_array().or_fail_with("messages array");
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[0]["content"], "base");
        assert_eq!(msgs[1]["role"], "user");
        assert_eq!(
            msgs[1]["content"],
            "<turn_context>\nrole: check fresno weather\n</turn_context>\n\nwake up"
        );
    }

    #[test]
    fn prompt_prefix_hash_ignores_volatile_suffix() {
        let mut stable = super::ChatOptions::new("https://api.openai.com", "k", "m");
        stable.system_prompt_blocks = Some(vec![super::SystemPromptBlock::cached("base")]);
        let mut with_tail = stable.clone();
        with_tail.volatile_suffix_blocks =
            Some(vec![super::SystemPromptBlock::uncached("todos v2")]);
        let tools = ["read", "write"];
        assert_eq!(
            super::prompt_prefix_hash(&stable, &tools),
            super::prompt_prefix_hash(&with_tail, &tools)
        );
        with_tail.system_prompt_blocks =
            Some(vec![super::SystemPromptBlock::cached("base changed")]);
        assert_ne!(
            super::prompt_prefix_hash(&stable, &tools),
            super::prompt_prefix_hash(&with_tail, &tools)
        );
    }

    #[test]
    fn fail_partial_wraps_cause_with_messages() {
        let messages = vec![
            ChatMessage::text("user", "hello"),
            ChatMessage::text("assistant", "partial"),
        ];
        let err = super::fail_partial(super::ChatError::MaxToolRounds(3), &messages, 0);
        let partial = err.partial_messages().or_fail_with("partial messages");
        assert_eq!(partial.len(), 2);
        assert!(matches!(
            err.root_cause(),
            super::ChatError::MaxToolRounds(3)
        ));
        assert_eq!(err.to_string(), "exceeded max tool rounds (3)");
    }

    #[test]
    fn fail_partial_keeps_messages_on_cancel() {
        let messages = vec![
            ChatMessage::text("user", "hello"),
            ChatMessage::text("assistant", "partial"),
        ];
        let err = super::fail_partial(super::ChatError::Cancelled, &messages, 0);
        assert!(err.is_cancelled());
        let partial = err.partial_messages().or_fail_with("partial messages");
        assert_eq!(partial.len(), 2);
        assert_eq!(err.to_string(), "request cancelled");
    }

    #[test]
    fn detects_transient_stream_stalls() {
        assert!(super::detail_is_transient_stream_stall(
            "HTTP request failed: error decoding response body"
        ));
        assert!(super::detail_is_transient_stream_stall(
            "operation timed out"
        ));
        assert!(super::detail_is_transient_stream_stall("connection reset"));
        assert!(!super::detail_is_transient_stream_stall(
            "HTTP 400: invalid_request"
        ));
    }

    #[test]
    fn retries_stalled_round_only_before_tokens() {
        let err = super::ChatError::Api("error decoding response body".into());
        assert!(super::should_retry_stalled_stream_round(&err, 0, "", false));
        assert!(super::should_retry_stalled_stream_round(&err, 1, "", false));
        assert!(!super::should_retry_stalled_stream_round(
            &err, 2, "", false
        ));
        assert!(!super::should_retry_stalled_stream_round(
            &err, 0, "hello", false
        ));
        assert!(!super::should_retry_stalled_stream_round(&err, 0, "", true));
        assert!(!super::should_retry_stalled_stream_round(
            &super::ChatError::Cancelled,
            0,
            "",
            false
        ));
    }
}

#[cfg(test)]
mod dispatch_freshness_tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    use async_trait::async_trait;
    use serde_json::{Value, json};
    use tokio::sync::Mutex;

    use super::{DispatchCtx, dispatch_one, new_tool_loop_guard};
    use crate::events::{CollectingSubscriber, ProcessEventKind, StatusEmitter};
    use crate::fixture::Fixture as _;
    use crate::hooks::HookRegistry;
    use crate::openai::{FunctionCall, ToolCall};
    use crate::tools::{Tool, ToolInvokeError, ToolRegistry, ToolSpec};

    struct CountingRead {
        calls: AtomicU32,
        content: Arc<Mutex<String>>,
    }

    #[async_trait]
    impl Tool for CountingRead {
        fn spec(&self) -> ToolSpec {
            ToolSpec::new("read", json!({"type": "object"}))
        }

        async fn call(&self, _arguments: Value) -> Result<Value, ToolInvokeError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let content = self.content.lock().await.clone();
            Ok(json!({ "ok": true, "content": content }))
        }
    }

    struct CountingEdit {
        calls: AtomicU32,
        content: Arc<Mutex<String>>,
    }

    #[async_trait]
    impl Tool for CountingEdit {
        fn spec(&self) -> ToolSpec {
            ToolSpec::new("edit", json!({"type": "object"}))
        }

        async fn call(&self, arguments: Value) -> Result<Value, ToolInvokeError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let new_string = arguments
                .get("new_string")
                .and_then(Value::as_str)
                .unwrap_or("edited")
                .to_string();
            *self.content.lock().await = new_string.clone();
            Ok(json!({ "ok": true, "rel_path": "src/foo.rs" }))
        }
    }

    fn tool_call(id: &str, name: &str, args: Value) -> ToolCall {
        ToolCall {
            id: id.into(),
            kind: "function".into(),
            function: FunctionCall {
                name: name.into(),
                arguments: args.to_string(),
            },
        }
    }

    #[tokio::test]
    async fn read_edit_read_invokes_read_twice_and_returns_post_edit_state() {
        let content = Arc::new(Mutex::new("before".to_string()));
        let read = Arc::new(CountingRead {
            calls: AtomicU32::new(0),
            content: Arc::clone(&content),
        });
        let edit = Arc::new(CountingEdit {
            calls: AtomicU32::new(0),
            content: Arc::clone(&content),
        });
        let registry = ToolRegistry::new();
        registry
            .register(read.clone())
            .await
            .or_fail_with("register read");
        registry
            .register(edit.clone())
            .await
            .or_fail_with("register edit");
        let hooks = HookRegistry::new();
        let loop_guard = new_tool_loop_guard();
        let ctx = DispatchCtx {
            hooks: &hooks,
            registry: &registry,
            status_emitter: None,
            request_id: "req",
            round: 1,
            model: "test",
            emit_start: false,
            tool_result_max_chars: 0,
            loop_guard: Some(&loop_guard),
            cancel: None,
            code_allowlist: None,
            code_limits: Default::default(),
        };

        let first_read = dispatch_one(
            &tool_call("1", "read", json!({"path": "src/foo.rs"})),
            ctx.clone(),
        )
        .await
        .or_fail_with("first read");
        let first_text = first_read
            .content
            .as_ref()
            .and_then(|content| content.as_text())
            .or_fail_with("first read text");
        assert!(first_text.contains("before"));

        dispatch_one(
            &tool_call(
                "2",
                "edit",
                json!({
                    "path": "src/foo.rs",
                    "old_string": "before",
                    "new_string": "after"
                }),
            ),
            ctx.clone(),
        )
        .await
        .or_fail_with("edit");

        let second_read = dispatch_one(&tool_call("3", "read", json!({"path": "src/foo.rs"})), ctx)
            .await
            .or_fail_with("second read");
        let second_text = second_read
            .content
            .as_ref()
            .and_then(|content| content.as_text())
            .or_fail_with("second read text");
        assert!(
            second_text.contains("after"),
            "second read must return post-edit state, got {second_text}"
        );
        assert!(!second_text.contains("before"));
        assert_eq!(read.calls.load(Ordering::SeqCst), 2);
        assert_eq!(edit.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn tool_call_start_event_includes_arguments() {
        let read = Arc::new(CountingRead {
            calls: AtomicU32::new(0),
            content: Arc::new(Mutex::new("body".to_string())),
        });
        let registry = ToolRegistry::new();
        registry.register(read).await.or_fail_with("register read");
        let hooks = HookRegistry::new();
        let emitter = Arc::new(StatusEmitter::new());
        let collector = Arc::new(CollectingSubscriber::new());
        emitter.subscribe(collector.clone()).await;
        let ctx = DispatchCtx {
            hooks: &hooks,
            registry: &registry,
            status_emitter: Some(&emitter),
            request_id: "req",
            round: 1,
            model: "test",
            emit_start: true,
            tool_result_max_chars: 0,
            loop_guard: None,
            cancel: None,
            code_allowlist: None,
            code_limits: Default::default(),
        };
        let args = json!({"path": "src/foo.rs"}).to_string();
        dispatch_one(&tool_call("1", "read", json!({"path": "src/foo.rs"})), ctx)
            .await
            .or_fail_with("read");
        let events = collector.take_events().await;
        let start = events
            .iter()
            .find(|event| event.kind == ProcessEventKind::ToolCallStart)
            .or_fail_with("tool start");
        assert_eq!(
            start.metadata.get("arguments").map(String::as_str),
            Some(args.as_str())
        );
        let end = events
            .iter()
            .find(|event| event.kind == ProcessEventKind::ToolCallEnd)
            .or_fail_with("tool end");
        assert!(
            end.metadata
                .get("result")
                .is_some_and(|result| result.contains("body"))
        );
    }

    #[test]
    fn chat_rejects_an_embedding_model_reference() {
        let model_ref =
            crate::providers::parse_model_ref("openai:embedding:text-embedding-3-small");
        let Err(error) =
            super::resolve_chat_provider(&model_ref, &crate::providers::ProviderCredentials::new())
        else {
            panic!("embedding model must not resolve as chat");
        };
        assert!(matches!(
            error,
            super::ChatError::UnsupportedModelCapability(
                crate::providers::ModelCapability::Embedding
            )
        ));
    }

    #[tokio::test]
    async fn gateway_streams_anthropic_via_openai_sse_in_tool_loop() {
        use std::sync::Arc;
        use wiremock::matchers::{header, method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        use crate::guardrails::GuardrailRegistry;
        use crate::hooks::HookRegistry;
        use crate::http::{ClientConfig, HttpClient};
        use crate::openai::ChatMessage;
        use crate::providers::ProviderCredentials;
        use crate::tools::ToolRegistry;

        use super::StreamCallbacks;

        let server = MockServer::start().await;
        let sse = concat!(
            "data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello from gateway\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(header("authorization", "Bearer sgw-test"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .expect(1)
            .mount(&server)
            .await;

        let mut creds = ProviderCredentials::new();
        creds.set_gateway(server.uri(), "sgw-test");
        let mut options = super::ChatOptions::new("", "", "anthropic:claude-sonnet-4-5");
        options.provider_credentials = Some(Arc::new(creds));

        let http = HttpClient::new(ClientConfig::default()).or_fail_with("http");
        let tools = ToolRegistry::new();
        let hooks = HookRegistry::new();
        let guardrails = GuardrailRegistry::new();
        let mut chunks = String::new();

        let outcome = super::stream_complete_with_tools(
            &http,
            &tools,
            &hooks,
            &guardrails,
            vec![ChatMessage::text("user", "hi")],
            &options,
            StreamCallbacks::new(|delta: String| chunks.push_str(&delta), |_| {}),
        )
        .await
        .or_fail_with("gateway anthropic stream");

        assert_eq!(outcome.content, "hello from gateway");
        assert_eq!(chunks, "hello from gateway");
    }
}

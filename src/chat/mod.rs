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
mod truncate_tests;

#[cfg(test)]
mod dispatch_freshness_tests;

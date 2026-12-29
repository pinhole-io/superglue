//! Consumption of one streamed model response and its early tool calls.

use std::collections::BTreeMap;
use std::ops::ControlFlow;

use futures_util::stream::FuturesUnordered;
use futures_util::{Stream, StreamExt};

use super::StreamToolFut;
use super::turn::StreamTurn;
use crate::chat::dispatch::DispatchCtx;
use crate::chat::error::{ChatError, fail_partial, should_retry_stalled_stream_round};
use crate::chat::options::ChatOptions;
use crate::chat::stream::{
    FastChatChunkResult, FastChunkChoice, emit_reasoning_delta, heartbeat_stall,
    push_early_stream_tool, try_parse_fast_chat_chunk,
};
use crate::chat::stream_tools;
use crate::http::Error as HttpError;
use crate::http::sse::{HeartbeatAction, HeartbeatWatch, SseCallbackError, SseEventRef, SseParser};
use crate::openai::{ChatCompletionChunk, ChatMessage, ReasoningTrace};
use crate::proto;
use crate::providers::StreamRoundOutcome;
use crate::providers::anthropic_stream::{AnthropicStreamAccumulator, AnthropicStreamDelta};

/// Accumulated state of one streamed round.
pub(super) struct StreamRound<'a> {
    options: &'a ChatOptions,
    injected_prefix: usize,
    stall_retries: u32,
    is_anthropic: bool,
    has_router: bool,
    progress: HeartbeatWatch,
    round_content: String,
    tool_dispatch: stream_tools::StreamingToolDispatch,
    completed_tools: BTreeMap<String, ChatMessage>,
    dispatched_tool_ids: BTreeMap<String, ()>,
    in_flight: FuturesUnordered<StreamToolFut<'a>>,
    dispatch_ctx: DispatchCtx<'a>,
    anthropic_acc: AnthropicStreamAccumulator,
    reasoning_trace: ReasoningTrace,
    round_finish: Option<String>,
    round_usage: Option<proto::Usage>,
    stream_done: bool,
    retry_stalled_round: bool,
}

/// Receivers for the deltas of one SSE chunk.
struct DeltaSink<'c, FO, FR> {
    on_delta: &'c mut FO,
    on_reasoning_delta: &'c mut FR,
    keep_reasoning: bool,
    pending_reasoning: Vec<String>,
}

impl<FO, FR> DeltaSink<'_, FO, FR>
where
    FO: FnMut(String),
    FR: FnMut(String),
{
    fn reasoning(&mut self, text: String) {
        if self.keep_reasoning {
            (self.on_reasoning_delta)(text.clone());
            self.pending_reasoning.push(text);
        } else {
            (self.on_reasoning_delta)(text);
        }
    }
}

impl<'a> StreamRound<'a> {
    pub(super) fn new(turn: &StreamTurn<'a>, is_anthropic: bool, stall_retries: u32) -> Self {
        Self {
            options: turn.options,
            injected_prefix: turn.injected_prefix,
            stall_retries,
            is_anthropic,
            has_router: turn.active_set.has_router(),
            progress: HeartbeatWatch::new(turn.http.config.stream_idle_timeout),
            round_content: String::with_capacity(512),
            tool_dispatch: stream_tools::StreamingToolDispatch::new(),
            completed_tools: BTreeMap::new(),
            dispatched_tool_ids: BTreeMap::new(),
            in_flight: FuturesUnordered::new(),
            dispatch_ctx: turn.dispatch_ctx(),
            anthropic_acc: AnthropicStreamAccumulator::new(),
            reasoning_trace: ReasoningTrace::default(),
            round_finish: None,
            round_usage: None,
            stream_done: false,
            retry_stalled_round: false,
        }
    }

    /// Read the stream until it ends and every early tool call finishes.
    ///
    /// Returns `true` when the round stalled before the first token and should be retried.
    pub(super) async fn consume<S, FO, FR>(
        &mut self,
        byte_stream: &mut S,
        messages: &[ChatMessage],
        on_delta: &mut FO,
        on_reasoning_delta: &mut FR,
    ) -> Result<bool, ChatError>
    where
        S: Stream<Item = Result<bytes::Bytes, HttpError>> + Unpin + Send,
        FO: FnMut(String) + Send,
        FR: FnMut(String) + Send,
    {
        let options = self.options;
        let injected_prefix = self.injected_prefix;
        let mut parser = SseParser::new();

        while !self.stream_done || !self.in_flight.is_empty() {
            tokio::select! {
                biased;
                _ = async {
                    if let Some(token) = &options.cancel {
                        token.cancelled().await;
                    } else {
                        std::future::pending::<()>().await;
                    }
                }, if options.cancel.is_some() => {
                    return Err(fail_partial(
                        ChatError::Cancelled,
                        messages,
                        injected_prefix,
                    ));
                }
                result = self.in_flight.next(), if !self.in_flight.is_empty() => {
                    match result {
                        Some(Ok((id, msg))) => {
                            self.completed_tools.insert(id, msg);
                        }
                        Some(Err(e)) => {
                            return Err(fail_partial(e, messages, injected_prefix));
                        }
                        None => {}
                    }
                }
                chunk = byte_stream.next(), if !self.stream_done => {
                    let Some(chunk) = chunk else {
                        self.stream_done = true;
                        continue;
                    };
                    let bytes = match chunk {
                        Ok(bytes) => bytes,
                        Err(e) => {
                            self.handle_stall(ChatError::from(e), messages)?;
                            continue;
                        }
                    };
                    let mut sink = DeltaSink {
                        on_delta: &mut *on_delta,
                        on_reasoning_delta: &mut *on_reasoning_delta,
                        keep_reasoning: options.status_emitter.is_some(),
                        pending_reasoning: Vec::new(),
                    };
                    let sse_outcome = parser
                        .push_bytes_with(&bytes, |event| self.handle_event(event, &mut sink))
                        .map_err(|err| {
                            let chat_err = match err {
                                SseCallbackError::Parse(e) => {
                                    ChatError::Http(HttpError::InvalidJson(e.to_string()))
                                }
                                SseCallbackError::Callback(e) => e,
                            };
                            fail_partial(chat_err, messages, injected_prefix)
                        })?;

                    for text in sink.pending_reasoning {
                        emit_reasoning_delta(
                            options.status_emitter.as_ref(),
                            self.dispatch_ctx.request_id,
                            &options.model,
                            self.dispatch_ctx.round,
                            &text,
                        )
                        .await;
                    }

                    match self.progress.observe_chunk(
                        &parser,
                        sse_outcome.saw_model_event,
                        self.round_finish.is_some(),
                    ) {
                        HeartbeatAction::Ignore => continue,
                        HeartbeatAction::Finish => {
                            self.stream_done = true;
                            continue;
                        }
                        HeartbeatAction::Stall => {
                            self.handle_stall(heartbeat_stall(), messages)?;
                            continue;
                        }
                        HeartbeatAction::Model => {}
                    }
                }
            }
        }

        Ok(self.retry_stalled_round)
    }

    fn handle_stall(
        &mut self,
        chat_err: ChatError,
        messages: &[ChatMessage],
    ) -> Result<(), ChatError> {
        let tools_started = !self.completed_tools.is_empty()
            || !self.dispatched_tool_ids.is_empty()
            || !self.in_flight.is_empty();
        if should_retry_stalled_stream_round(
            &chat_err,
            self.stall_retries,
            &self.round_content,
            tools_started,
        ) {
            self.retry_stalled_round = true;
            self.stream_done = true;
            Ok(())
        } else {
            Err(fail_partial(chat_err, messages, self.injected_prefix))
        }
    }

    fn handle_event<FO, FR>(
        &mut self,
        event: SseEventRef<'_>,
        sink: &mut DeltaSink<'_, FO, FR>,
    ) -> Result<ControlFlow<()>, ChatError>
    where
        FO: FnMut(String),
        FR: FnMut(String),
    {
        if event.event == Some("error") {
            return Err(ChatError::Api(format!(
                "stream error event: {}",
                event.data.trim()
            )));
        }
        let data = event.data.trim();
        if data == "[DONE]" {
            self.stream_done = true;
            return Ok(ControlFlow::Break(()));
        }
        if data.is_empty() {
            return Ok(ControlFlow::Continue(()));
        }
        if self.is_anthropic {
            return self.handle_anthropic(data, sink);
        }
        if let Some(fast) = try_parse_fast_chat_chunk(data) {
            if let FastChatChunkResult::One(choice) = fast {
                self.handle_fast_choice(choice, sink);
            }
        } else {
            self.handle_chat_chunk(data, sink)?;
        }
        Ok(ControlFlow::Continue(()))
    }

    fn handle_anthropic<FO, FR>(
        &mut self,
        data: &str,
        sink: &mut DeltaSink<'_, FO, FR>,
    ) -> Result<ControlFlow<()>, ChatError>
    where
        FO: FnMut(String),
        FR: FnMut(String),
    {
        if let Some(delta) = self
            .anthropic_acc
            .apply_sse_data(data)
            .map_err(ChatError::Serde)?
        {
            match delta {
                AnthropicStreamDelta::Text(t) => {
                    self.round_content.push_str(&t);
                    (sink.on_delta)(t);
                }
                AnthropicStreamDelta::Thinking(t) => sink.reasoning(t),
            }
        }
        // Anthropic never sends `[DONE]`; stop at `message_stop`
        // rather than waiting for the socket to close.
        if self.anthropic_acc.is_terminal() {
            self.stream_done = true;
            return Ok(ControlFlow::Break(()));
        }
        Ok(ControlFlow::Continue(()))
    }

    fn handle_fast_choice<FO, FR>(
        &mut self,
        choice: FastChunkChoice<'_>,
        sink: &mut DeltaSink<'_, FO, FR>,
    ) where
        FO: FnMut(String),
        FR: FnMut(String),
    {
        self.reasoning_trace.observe_text_fields(
            choice.delta.reasoning_content.as_deref(),
            choice.delta.reasoning.as_deref(),
        );
        if let Some(text) = choice.delta.reasoning_text() {
            sink.reasoning(text.to_string());
        }
        if let Some(fr) = choice.finish_reason {
            self.round_finish = Some(fr.into_owned());
        }
        if let Some(delta) = choice.delta.content
            && !delta.is_empty()
        {
            self.round_content.push_str(&delta);
            (sink.on_delta)(delta.into_owned());
        }
    }

    fn handle_chat_chunk<FO, FR>(
        &mut self,
        data: &str,
        sink: &mut DeltaSink<'_, FO, FR>,
    ) -> Result<(), ChatError>
    where
        FO: FnMut(String),
        FR: FnMut(String),
    {
        let chunk: ChatCompletionChunk = serde_json::from_str(data).map_err(ChatError::Serde)?;
        for choice in &chunk.choices {
            self.reasoning_trace.observe_delta(&choice.delta);
            if let Some(text) = choice.delta.reasoning_text() {
                sink.reasoning(text);
            }
        }
        let prev_len = self.round_content.len();
        let ready = stream_tools::apply_openai_chunk(
            &chunk,
            &mut self.round_content,
            &mut self.tool_dispatch,
            &mut self.round_finish,
            &mut self.round_usage,
        );
        if self.round_content.len() > prev_len {
            (sink.on_delta)(self.round_content[prev_len..].to_string());
        }
        if !self.has_router {
            for tc in ready {
                push_early_stream_tool(
                    tc,
                    &mut self.in_flight,
                    &mut self.dispatched_tool_ids,
                    self.dispatch_ctx.clone(),
                );
            }
        }
        Ok(())
    }

    /// Finish the remaining early tool calls and build the round outcome.
    pub(super) async fn finish(
        mut self,
        messages: &[ChatMessage],
    ) -> Result<(StreamRoundOutcome, BTreeMap<String, ChatMessage>), ChatError> {
        if !self.is_anthropic && !self.has_router {
            for tc in self.tool_dispatch.drain_at_round_end() {
                push_early_stream_tool(
                    tc,
                    &mut self.in_flight,
                    &mut self.dispatched_tool_ids,
                    self.dispatch_ctx.clone(),
                );
            }
            while let Some(result) = self.in_flight.next().await {
                let (id, msg) =
                    result.map_err(|e| fail_partial(e, messages, self.injected_prefix))?;
                self.completed_tools.insert(id, msg);
            }
        }

        let round = if self.is_anthropic {
            self.anthropic_acc.into_round_outcome()
        } else {
            let tool_calls = self.tool_dispatch.finish_remaining();
            StreamRoundOutcome {
                content: self.round_content,
                tool_calls,
                finish_reason: self.round_finish,
                usage: self.round_usage,
                provider_blocks: self.reasoning_trace.to_provider_blocks(),
            }
        };
        Ok((round, self.completed_tools))
    }
}

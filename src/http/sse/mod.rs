//! Minimal Server-Sent Events (SSE) framing parser for LLM-style streams.

use std::borrow::Cow;
use std::ops::ControlFlow;
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use memchr::memmem::Finder;

use crate::http::error::Error;

/// Wait this long for `[DONE]` after a terminal chunk when the socket stays open.
const STREAM_TAIL_GRACE: Duration = Duration::from_secs(1);

static SSE_DELIM_FINDER: LazyLock<Finder<'static>> = LazyLock::new(|| Finder::new(b"\n\n"));

/// One SSE event after a blank line delimiter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseEvent {
    pub event: Option<String>,
    pub id: Option<String>,
    /// Concatenated `data:` lines with `\n` between them (SSE spec).
    pub data: String,
}

/// Borrowed view of one SSE event emitted by [`SseParser::push_bytes_with`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseEventRef<'a> {
    pub event: Option<&'a str>,
    pub id: Option<&'a str>,
    /// Concatenated `data:` lines with `\n` between them (SSE spec), borrowed when single-line.
    pub data: Cow<'a, str>,
}

impl SseEventRef<'_> {
    /// True when the event carries no event name, id, or non-whitespace data.
    #[must_use]
    pub fn is_empty_heartbeat(&self) -> bool {
        self.event.is_none() && self.id.is_none() && self.data.trim().is_empty()
    }

    /// Convert this borrowed event into an owned [`SseEvent`].
    #[must_use]
    pub fn into_owned(self) -> SseEvent {
        SseEvent {
            event: self.event.map(str::to_string),
            id: self.id.map(str::to_string),
            data: self.data.into_owned(),
        }
    }
}

/// Summary of one [`SseParser::push_bytes_with`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SseChunkOutcome {
    /// True if at least one non-heartbeat SSE event was completed in this chunk.
    pub saw_model_event: bool,
    /// True if the callback returned `ControlFlow::Break(())`.
    pub stopped: bool,
}

/// Error returned by [`SseParser::push_bytes_with`].
#[derive(Debug, thiserror::Error)]
pub enum SseCallbackError<E> {
    #[error(transparent)]
    Parse(#[from] Error),
    #[error(transparent)]
    Callback(E),
}

/// Incremental SSE parser: feed UTF-8 text or raw wire bytes; emitted events are removed from the internal buffer.
#[derive(Debug, Default)]
pub struct SseParser {
    buf: String,
    read_pos: usize,
    scan_offset: usize,
    utf8_carry: [u8; 3],
    utf8_carry_len: u8,
}

impl SseParser {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// True when no buffered partial event or UTF-8 carry bytes remain.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.read_pos >= self.buf.len() && self.utf8_carry_len == 0
    }

    /// Push more text from the wire; returns completed events.
    pub fn push_str(&mut self, chunk: &str) -> Result<Vec<SseEvent>, Error> {
        if chunk.is_empty() {
            return Ok(Vec::new());
        }
        if self.utf8_carry_len > 0 {
            self.buf.push('\u{FFFD}');
            self.utf8_carry_len = 0;
        }
        self.buf.push_str(chunk);
        self.drain_complete_events()
    }

    /// Push raw wire bytes, preserving multi-byte UTF-8 sequences split across chunks.
    pub fn push_bytes(&mut self, chunk: &[u8]) -> Result<Vec<SseEvent>, Error> {
        if chunk.is_empty() && self.read_pos >= self.buf.len() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        self.push_bytes_with(chunk, |ev| {
            out.push(ev.into_owned());
            Ok::<_, std::convert::Infallible>(ControlFlow::Continue(()))
        })
        .map_err(|err| match err {
            SseCallbackError::Parse(e) => e,
            SseCallbackError::Callback(never) => match never {},
        })?;
        Ok(out)
    }

    /// Push raw wire bytes and invoke `on_event` for each complete SSE event without allocating `Vec<SseEvent>`.
    pub fn push_bytes_with<E>(
        &mut self,
        chunk: &[u8],
        mut on_event: impl FnMut(SseEventRef<'_>) -> Result<ControlFlow<()>, E>,
    ) -> Result<SseChunkOutcome, SseCallbackError<E>> {
        if !chunk.is_empty() {
            self.append_utf8_bytes(chunk);
        }
        self.drain_complete_events_with(&mut on_event)
    }

    /// Append UTF-8 from `bytes`. The carry is always a valid, incomplete prefix.
    fn append_utf8_bytes(&mut self, mut bytes: &[u8]) {
        let carry_len = usize::from(self.utf8_carry_len);
        if carry_len > 0 {
            let needed = (4 - carry_len).min(bytes.len());
            let mut tmp = [0u8; 4];
            tmp[..carry_len].copy_from_slice(&self.utf8_carry[..carry_len]);
            tmp[carry_len..carry_len + needed].copy_from_slice(&bytes[..needed]);
            let combined_len = carry_len + needed;
            match std::str::from_utf8(&tmp[..combined_len]) {
                Ok(s) => {
                    self.buf.push_str(s);
                    self.utf8_carry_len = 0;
                    bytes = &bytes[needed..];
                }
                Err(err) => {
                    if let (0, None) = (err.valid_up_to(), err.error_len()) {
                        self.utf8_carry[..combined_len].copy_from_slice(&tmp[..combined_len]);
                        self.utf8_carry_len = combined_len as u8;
                        return;
                    }
                    let consumed = Self::push_until_invalid(&mut self.buf, &tmp, err);
                    self.utf8_carry_len = 0;
                    bytes = &bytes[consumed.saturating_sub(carry_len)..];
                }
            }
        }

        while !bytes.is_empty() {
            match std::str::from_utf8(bytes) {
                Ok(s) => {
                    self.buf.push_str(s);
                    break;
                }
                Err(err) => {
                    let consumed = Self::push_until_invalid(&mut self.buf, bytes, err);
                    bytes = &bytes[consumed..];
                    if err.error_len().is_none() {
                        self.utf8_carry[..bytes.len()].copy_from_slice(bytes);
                        self.utf8_carry_len = bytes.len() as u8;
                        break;
                    }
                }
            }
        }
    }

    /// Append the valid prefix and one replacement char for an invalid sequence.
    /// Returns the number of consumed bytes.
    fn push_until_invalid(buf: &mut String, bytes: &[u8], err: std::str::Utf8Error) -> usize {
        let valid = err.valid_up_to();
        if let Ok(prefix) = std::str::from_utf8(&bytes[..valid]) {
            buf.push_str(prefix);
        }
        match err.error_len() {
            Some(bad_len) => {
                buf.push('\u{FFFD}');
                valid + bad_len
            }
            None => valid,
        }
    }

    fn drain_complete_events(&mut self) -> Result<Vec<SseEvent>, Error> {
        let mut out = Vec::new();
        self.drain_complete_events_with(&mut |ev: SseEventRef<'_>| {
            out.push(ev.into_owned());
            Ok::<_, std::convert::Infallible>(ControlFlow::Continue(()))
        })
        .map_err(|err| match err {
            SseCallbackError::Parse(e) => e,
            SseCallbackError::Callback(never) => match never {},
        })?;
        Ok(out)
    }

    fn drain_complete_events_with<E>(
        &mut self,
        on_event: &mut impl FnMut(SseEventRef<'_>) -> Result<ControlFlow<()>, E>,
    ) -> Result<SseChunkOutcome, SseCallbackError<E>> {
        let mut consumed = self.read_pos;
        let mut search_from = self.scan_offset.clamp(self.read_pos, self.buf.len());
        let mut saw_model_event = false;

        while let Some(rel) = SSE_DELIM_FINDER.find(&self.buf.as_bytes()[search_from..]) {
            let pos = search_from + rel;
            let ev = match Self::parse_event_block_ref(&self.buf[consumed..pos]) {
                Ok(Some(ev)) => ev,
                Ok(None) => {
                    consumed = pos + 2;
                    search_from = consumed;
                    continue;
                }
                Err(err) => {
                    self.consume_prefix(pos + 2);
                    return Err(SseCallbackError::Parse(err));
                }
            };
            if !ev.is_empty_heartbeat() {
                saw_model_event = true;
            }
            let flow = match on_event(ev) {
                Ok(flow) => flow,
                Err(err) => {
                    self.consume_prefix(pos + 2);
                    return Err(SseCallbackError::Callback(err));
                }
            };
            consumed = pos + 2;
            search_from = consumed;
            if flow.is_break() {
                self.consume_prefix(consumed);
                return Ok(SseChunkOutcome {
                    saw_model_event,
                    stopped: true,
                });
            }
        }
        self.consume_prefix(consumed);
        // Keep one byte so a delimiter split across chunks is still found.
        self.scan_offset = self.buf.len().saturating_sub(1).max(self.read_pos);
        Ok(SseChunkOutcome {
            saw_model_event,
            stopped: false,
        })
    }

    fn consume_prefix(&mut self, consumed: usize) {
        if consumed >= self.buf.len() {
            self.buf.clear();
            self.read_pos = 0;
        } else if consumed >= 4096 && consumed >= self.buf.len() / 2 {
            self.buf.drain(..consumed);
            self.read_pos = 0;
        } else {
            self.read_pos = consumed;
        }
        self.scan_offset = self.read_pos;
    }

    fn parse_event_block_ref(block: &str) -> Result<Option<SseEventRef<'_>>, Error> {
        if block.is_empty() {
            return Ok(None);
        }
        let mut event = None;
        let mut id = None;
        let mut data: Option<Cow<'_, str>> = None;
        for line in block.split('\n') {
            let line = line.strip_suffix('\r').unwrap_or(line);
            if line.is_empty() {
                continue;
            }
            if line.starts_with(':') {
                // Comment / heartbeat — ignore.
                continue;
            }
            if let Some(v) = line.strip_prefix("event:") {
                event = Some(v.trim());
            } else if let Some(v) = line.strip_prefix("id:") {
                id = Some(v.trim());
            } else if let Some(v) = line.strip_prefix("data:") {
                let piece = v.trim_start();
                match &mut data {
                    None => data = Some(Cow::Borrowed(piece)),
                    Some(existing) => {
                        let owned = existing.to_mut();
                        owned.push('\n');
                        owned.push_str(piece);
                    }
                }
            } else {
                return Err(Error::SseParse(format!("unrecognized SSE line: {line}")));
            }
        }
        Ok(Some(SseEventRef {
            event,
            id,
            data: data.unwrap_or(Cow::Borrowed("")),
        }))
    }

    /// True when the unfinished buffer is blank or only SSE comment lines.
    fn partial_is_heartbeat(&self) -> bool {
        if self.utf8_carry_len > 0 {
            return false;
        }
        let buf = self.buf[self.read_pos..].trim_start_matches(['\r', '\n']);
        buf.split('\n').all(|line| {
            let line = line.strip_suffix('\r').unwrap_or(line);
            line.is_empty() || line.starts_with(':')
        })
    }
}

impl SseEvent {
    fn is_empty_heartbeat(&self) -> bool {
        self.event.is_none() && self.id.is_none() && self.data.trim().is_empty()
    }
}

/// What to do with one SSE chunk after heartbeats are separated from model bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeartbeatAction {
    /// The chunk has model data. Parse `events`.
    Model,
    /// Provider heartbeat. Keep reading.
    Ignore,
    /// A terminal chunk was already seen, and only heartbeats followed.
    Finish,
    /// No model bytes arrived within the idle window.
    Stall,
}

/// Idle clock that provider comment keepalives must not reset.
///
/// OpenRouter sends `: OPENROUTER PROCESSING` while a model is queued or silent.
/// Those bytes keep the socket idle timer alive. This clock moves only on model data.
#[derive(Debug)]
pub struct HeartbeatWatch {
    idle: Duration,
    tail: Duration,
    last_progress: Instant,
}

impl HeartbeatWatch {
    /// `idle` is the configured stream idle timeout.
    #[must_use]
    pub fn new(idle: Duration) -> Self {
        Self::with_tail(idle, STREAM_TAIL_GRACE)
    }

    #[must_use]
    pub fn with_tail(idle: Duration, tail: Duration) -> Self {
        Self {
            idle,
            tail,
            last_progress: Instant::now(),
        }
    }

    /// Classify `events` from the latest chunk.
    ///
    /// `saw_terminal` is true when an earlier chunk already carried a finish signal.
    pub fn observe(
        &mut self,
        parser: &SseParser,
        events: &[SseEvent],
        saw_terminal: bool,
    ) -> HeartbeatAction {
        self.observe_chunk(
            parser,
            events.iter().any(|ev| !ev.is_empty_heartbeat()),
            saw_terminal,
        )
    }

    /// Classify a streaming chunk parsed via [`SseParser::push_bytes_with`].
    pub fn observe_chunk(
        &mut self,
        parser: &SseParser,
        saw_model_event: bool,
        saw_terminal: bool,
    ) -> HeartbeatAction {
        if saw_model_event || !parser.partial_is_heartbeat() {
            self.last_progress = Instant::now();
            return HeartbeatAction::Model;
        }
        let limit = if saw_terminal { self.tail } else { self.idle };
        if self.last_progress.elapsed() >= limit {
            if saw_terminal {
                HeartbeatAction::Finish
            } else {
                HeartbeatAction::Stall
            }
        } else {
            HeartbeatAction::Ignore
        }
    }
}

/// True when this chunk is only SSE comments, blank events, or an unfinished comment.
pub fn is_heartbeat_chunk(parser: &SseParser, events: &[SseEvent]) -> bool {
    events.iter().all(SseEvent::is_empty_heartbeat) && parser.partial_is_heartbeat()
}

#[cfg(test)]
mod tests;

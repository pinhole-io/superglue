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

    fn append_utf8_bytes(&mut self, mut bytes: &[u8]) {
        while self.utf8_carry_len > 0 && !bytes.is_empty() {
            let carry_len = self.utf8_carry_len as usize;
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
                    if err.valid_up_to() > 0 {
                        let valid = std::str::from_utf8(&tmp[..err.valid_up_to()])
                            .expect("valid_up_to guarantees valid UTF-8");
                        self.buf.push_str(valid);
                        let used_from_bytes = err.valid_up_to().saturating_sub(carry_len);
                        self.utf8_carry_len = 0;
                        bytes = &bytes[used_from_bytes..];
                    } else if let Some(bad_len) = err.error_len() {
                        self.buf.push('\u{FFFD}');
                        if bad_len < carry_len {
                            self.utf8_carry.copy_within(bad_len..carry_len, 0);
                            self.utf8_carry_len = (carry_len - bad_len) as u8;
                        } else {
                            let used_from_bytes = bad_len - carry_len;
                            self.utf8_carry_len = 0;
                            bytes = &bytes[used_from_bytes..];
                        }
                    } else {
                        self.utf8_carry[..combined_len].copy_from_slice(&tmp[..combined_len]);
                        self.utf8_carry_len = combined_len as u8;
                        return;
                    }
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
                    if err.valid_up_to() > 0 {
                        let valid = std::str::from_utf8(&bytes[..err.valid_up_to()])
                            .expect("valid_up_to guarantees valid UTF-8");
                        self.buf.push_str(valid);
                    }
                    if let Some(bad_len) = err.error_len() {
                        self.buf.push('\u{FFFD}');
                        bytes = &bytes[err.valid_up_to() + bad_len..];
                    } else {
                        let rem = &bytes[err.valid_up_to()..];
                        self.utf8_carry[..rem.len()].copy_from_slice(rem);
                        self.utf8_carry_len = rem.len() as u8;
                        break;
                    }
                }
            }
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
                    self.consume_prefix(pos + 2, pos + 2);
                    return Err(SseCallbackError::Parse(err));
                }
            };
            if !ev.is_empty_heartbeat() {
                saw_model_event = true;
            }
            let flow = match on_event(ev) {
                Ok(flow) => flow,
                Err(err) => {
                    self.consume_prefix(pos + 2, pos + 2);
                    return Err(SseCallbackError::Callback(err));
                }
            };
            consumed = pos + 2;
            search_from = consumed;
            if flow.is_break() {
                self.consume_prefix(consumed, consumed);
                return Ok(SseChunkOutcome {
                    saw_model_event,
                    stopped: true,
                });
            }
        }
        let next_scan = self.buf.len().saturating_sub(1).max(consumed);
        self.consume_prefix(consumed, next_scan);
        Ok(SseChunkOutcome {
            saw_model_event,
            stopped: false,
        })
    }

    fn consume_prefix(&mut self, consumed: usize, next_scan: usize) {
        self.read_pos = consumed.min(self.buf.len());
        self.scan_offset = next_scan.clamp(self.read_pos, self.buf.len());
        if self.read_pos >= self.buf.len() {
            self.buf.clear();
            self.read_pos = 0;
            self.scan_offset = 0;
        } else if self.read_pos >= 4096 && self.read_pos >= self.buf.len() / 2 {
            let shift = self.read_pos;
            self.buf.drain(..shift);
            self.read_pos = 0;
            self.scan_offset = self.scan_offset.saturating_sub(shift);
        }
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
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn parses_single_data_event() {
        let mut p = SseParser::new();
        let evs = p.push_str("data: hello\n\n").unwrap();
        assert_eq!(evs.len(), 1);
        assert_eq!(evs[0].data, "hello");
    }

    #[test]
    fn parses_event_and_multiline_data() {
        let mut p = SseParser::new();
        let chunk = "event: delta\nid: 1\ndata: line1\ndata: line2\n\n";
        let evs = p.push_str(chunk).unwrap();
        assert_eq!(evs[0].event.as_deref(), Some("delta"));
        assert_eq!(evs[0].id.as_deref(), Some("1"));
        assert_eq!(evs[0].data, "line1\nline2");
    }

    #[test]
    fn split_across_chunks() {
        let mut p = SseParser::new();
        assert!(p.push_str("data: a").unwrap().is_empty());
        let evs = p.push_str("\n\n").unwrap();
        assert_eq!(evs.len(), 1);
        assert_eq!(evs[0].data, "a");
    }

    #[test]
    fn parses_multiple_events_from_one_chunk() {
        let mut p = SseParser::new();
        let evs = p.push_str("data: one\n\ndata: two\n\ndata: three").unwrap();
        assert_eq!(evs.len(), 2);
        assert_eq!(evs[0].data, "one");
        assert_eq!(evs[1].data, "two");
        let final_event = p.push_str("\n\n").unwrap();
        assert_eq!(final_event.len(), 1);
        assert_eq!(final_event[0].data, "three");
    }

    #[tokio::test]
    async fn a_split_comment_does_not_reset_idle() {
        let mut parser = SseParser::new();
        let mut watch =
            HeartbeatWatch::with_tail(Duration::from_millis(50), Duration::from_secs(5));
        tokio::time::sleep(Duration::from_millis(40)).await;
        let events = parser.push_str(": OPEN").unwrap();
        assert_eq!(
            watch.observe(&parser, &events, false),
            HeartbeatAction::Ignore
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
        let events = parser.push_str("ROUTER PROCESSING\n\n").unwrap();
        assert_eq!(
            watch.observe(&parser, &events, false),
            HeartbeatAction::Stall
        );
    }

    #[tokio::test]
    async fn model_bytes_reset_the_idle_window() {
        let mut parser = SseParser::new();
        let mut watch =
            HeartbeatWatch::with_tail(Duration::from_millis(50), Duration::from_secs(5));
        let partial = parser.push_str("data: {\"a\"").unwrap();
        assert_eq!(
            watch.observe(&parser, &partial, false),
            HeartbeatAction::Model
        );
        tokio::time::sleep(Duration::from_millis(40)).await;
        let events = parser.push_str("\":1}\n\n").unwrap();
        assert_eq!(
            watch.observe(&parser, &events, false),
            HeartbeatAction::Model
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
        let events = parser.push_str(": OPENROUTER PROCESSING\n\n").unwrap();
        assert_eq!(
            watch.observe(&parser, &events, false),
            HeartbeatAction::Ignore
        );
    }

    #[tokio::test]
    async fn comments_after_a_terminal_chunk_finish_the_stream() {
        let mut parser = SseParser::new();
        let mut watch =
            HeartbeatWatch::with_tail(Duration::from_secs(5), Duration::from_millis(30));
        let events = parser.push_str("data: {\"choices\":[]}\n\n").unwrap();
        assert_eq!(
            watch.observe(&parser, &events, false),
            HeartbeatAction::Model
        );
        tokio::time::sleep(Duration::from_millis(40)).await;
        let events = parser.push_str(": OPENROUTER PROCESSING\n\n").unwrap();
        assert_eq!(
            watch.observe(&parser, &events, true),
            HeartbeatAction::Finish
        );
    }

    #[test]
    fn parses_error_event_type() {
        let mut p = SseParser::new();
        let evs = p
            .push_str("event: error\ndata: {\"error\":\"boom\"}\n\n")
            .unwrap();
        assert_eq!(evs.len(), 1);
        assert_eq!(evs[0].event.as_deref(), Some("error"));
        assert_eq!(evs[0].data, "{\"error\":\"boom\"}");
    }

    #[test]
    fn push_bytes_preserves_split_multibyte_utf8() {
        let mut p = SseParser::new();
        let payload = "data: hello 🦀 café\n\n".as_bytes();
        // Split every single byte to exercise 4-byte emoji and 2-byte accented carryover.
        let mut collected = Vec::new();
        for byte in payload {
            collected.extend(p.push_bytes(std::slice::from_ref(byte)).unwrap());
        }
        assert_eq!(collected.len(), 1);
        assert_eq!(collected[0].data, "hello 🦀 café");
    }

    #[test]
    fn push_bytes_with_borrows_single_line_and_stops_on_break() {
        let mut p = SseParser::new();
        let chunk = b"data: first\n\ndata: second\n\ndata: third\n\n";
        let mut seen = Vec::new();
        let outcome = p
            .push_bytes_with(chunk, |ev| {
                assert!(matches!(ev.data, Cow::Borrowed(_)));
                seen.push(ev.data.into_owned());
                if seen.len() == 2 {
                    Ok::<_, std::convert::Infallible>(ControlFlow::Break(()))
                } else {
                    Ok(ControlFlow::Continue(()))
                }
            })
            .unwrap();
        assert!(outcome.stopped);
        assert!(outcome.saw_model_event);
        assert_eq!(seen, vec!["first", "second"]);

        let rest = p.push_bytes(b"").unwrap();
        assert_eq!(rest.len(), 1);
        assert_eq!(rest[0].data, "third");
    }

    #[test]
    fn push_bytes_replaces_invalid_utf8_without_corrupting_following_text() {
        let mut p = SseParser::new();
        let chunk = b"data: ok\xff!\n\n";
        let evs = p.push_bytes(chunk).unwrap();
        assert_eq!(evs.len(), 1);
        assert_eq!(evs[0].data, "ok\u{FFFD}!");
    }

    #[test]
    fn read_cursor_compacts_large_partial_stream_and_resets_cleanly() {
        let mut p = SseParser::new();
        let padding = "x".repeat(5000);
        // Chunk 1: complete 5000-byte event + start of a second incomplete event.
        let chunk1 = format!("data: {padding}\n\ndata: partial_");
        let evs1 = p.push_bytes(chunk1.as_bytes()).unwrap();
        assert_eq!(evs1.len(), 1);
        assert_eq!(evs1[0].data.len(), 5000);
        assert!(!p.is_empty());

        // Chunk 2: complete second event + trailing partial event.
        let chunk2 = format!("tail\n\ndata: {padding}\n\ndata: next");
        let evs2 = p.push_bytes(chunk2.as_bytes()).unwrap();
        assert_eq!(evs2.len(), 2);
        assert_eq!(evs2[0].data, "partial_tail");
        assert_eq!(evs2[1].data.len(), 5000);

        // Chunk 3: finish final event cleanly -> empty parser.
        let evs3 = p.push_bytes(b"_end\n\n").unwrap();
        assert_eq!(evs3.len(), 1);
        assert_eq!(evs3[0].data, "next_end");
        assert!(p.is_empty());
    }
}

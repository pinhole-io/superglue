use std::convert::Infallible;
use std::time::Duration;

use proptest::prelude::*;

use super::*;
use crate::fixture::Fixture as _;

/// Parse `chunks` and return every event before the first error,
/// whether an error occurred, and the parser state.
fn parse_chunks<'a>(
    chunks: impl IntoIterator<Item = &'a [u8]>,
) -> (Vec<SseEvent>, bool, SseParser) {
    let mut parser = SseParser::new();
    let mut events = Vec::new();
    for chunk in chunks {
        let result = parser.push_bytes_with(chunk, |ev| {
            events.push(ev.into_owned());
            Ok::<_, Infallible>(ControlFlow::Continue(()))
        });
        if result.is_err() {
            return (events, true, parser);
        }
    }
    (events, false, parser)
}

fn split_at_points(bytes: &[u8], mut points: Vec<usize>) -> Vec<&[u8]> {
    points
        .iter_mut()
        .for_each(|point| *point = (*point).min(bytes.len()));
    points.sort_unstable();
    let mut chunks = Vec::new();
    let mut start = 0;
    for point in points {
        chunks.push(&bytes[start..point]);
        start = point;
    }
    chunks.push(&bytes[start..]);
    chunks
}

/// SSE-shaped bytes mixed with valid and invalid UTF-8 sequences.
fn sse_stream() -> impl Strategy<Value = Vec<u8>> {
    let piece = prop_oneof![
        4 => Just(b"data: ".to_vec()),
        2 => Just(b"event: delta".to_vec()),
        2 => Just(b"id: 7".to_vec()),
        2 => Just(b": ping".to_vec()),
        4 => Just(b"\n".to_vec()),
        4 => Just(b"\n\n".to_vec()),
        1 => Just(b"\r\n".to_vec()),
        3 => "[a-z0-9{}]{0,6}".prop_map(String::into_bytes),
        2 => Just("é€🦀".as_bytes().to_vec()),
        1 => prop::collection::vec(0x80u8..=0xff, 1..4),
        1 => Just(b"junk".to_vec()),
    ];
    prop::collection::vec(piece, 0..40).prop_map(|pieces| pieces.concat())
}

proptest! {
    #[test]
    fn push_bytes_accepts_arbitrary_bytes(
        chunks in prop::collection::vec(prop::collection::vec(any::<u8>(), 0..64), 0..8)
    ) {
        let mut parser = SseParser::new();
        for chunk in &chunks {
            let _ = parser.push_bytes(chunk);
        }
        let _ = parser.push_bytes(b"\n\n");
    }

    #[test]
    fn sse_chunking_does_not_change_events(
        stream in sse_stream(),
        points in prop::collection::vec(0usize..400, 0..12),
    ) {
        let (whole, whole_failed, whole_parser) = parse_chunks([stream.as_slice()]);
        let (split, split_failed, split_parser) =
            parse_chunks(split_at_points(&stream, points));
        prop_assert_eq!(whole, split);
        prop_assert_eq!(whole_failed, split_failed);
        if !whole_failed {
            prop_assert_eq!(
                &whole_parser.buf[whole_parser.read_pos..],
                &split_parser.buf[split_parser.read_pos..]
            );
            let carry = usize::from(whole_parser.utf8_carry_len);
            prop_assert_eq!(whole_parser.utf8_carry_len, split_parser.utf8_carry_len);
            prop_assert_eq!(&whole_parser.utf8_carry[..carry], &split_parser.utf8_carry[..carry]);
        }
    }

    #[test]
    fn utf8_decoding_matches_lossy_decoding(
        stream in sse_stream(),
        points in prop::collection::vec(0usize..400, 0..12),
    ) {
        let mut parser = SseParser::new();
        for chunk in split_at_points(&stream, points) {
            parser.append_utf8_bytes(chunk);
        }
        let mut decoded = parser.buf.clone();
        if parser.utf8_carry_len > 0 {
            decoded.push('\u{FFFD}');
        }
        prop_assert_eq!(decoded, String::from_utf8_lossy(&stream));
    }

    #[test]
    fn byte_by_byte_equals_one_chunk(stream in sse_stream()) {
        let (whole, whole_failed, _) = parse_chunks([stream.as_slice()]);
        let (single, single_failed, _) = parse_chunks(stream.chunks(1));
        prop_assert_eq!(whole, single);
        prop_assert_eq!(whole_failed, single_failed);
    }
}

fn data(events: &[SseEvent]) -> Vec<&str> {
    events.iter().map(|ev| ev.data.as_str()).collect()
}

#[test]
fn heartbeat_requires_no_name_id_or_data() {
    let cases = [
        (": ping\n\n", true),
        ("data:   \n\n", true),
        ("event: ping\n\n", false),
        ("id: 1\n\n", false),
        ("data: x\n\n", false),
    ];
    let idle = SseParser::new();
    for (block, heartbeat) in cases {
        let mut parser = SseParser::new();
        let mut events = Vec::new();
        let outcome = parser
            .push_bytes_with(block.as_bytes(), |ev| {
                assert_eq!(ev.is_empty_heartbeat(), heartbeat, "{block:?}");
                events.push(ev.into_owned());
                Ok::<_, Infallible>(ControlFlow::Continue(()))
            })
            .or_fail();
        assert_eq!(outcome.saw_model_event, !heartbeat, "{block:?}");
        assert_eq!(is_heartbeat_chunk(&idle, &events), heartbeat, "{block:?}");
    }
}

#[test]
fn partial_model_data_is_not_a_heartbeat() {
    let mut parser = SseParser::new();
    let events = parser.push_str(": ping\n\ndata: {").or_fail();
    assert!(!is_heartbeat_chunk(&parser, &events));

    let mut parser = SseParser::new();
    let events = parser.push_bytes(b": ping\n\n\xc3").or_fail();
    assert!(!parser.is_empty());
    assert!(!is_heartbeat_chunk(&parser, &events));
}

#[test]
fn push_str_replaces_pending_utf8_carry() {
    let mut parser = SseParser::new();
    assert!(parser.push_bytes(b"data: a\xc3").or_fail().is_empty());
    let events = parser.push_str("b\n\n").or_fail();
    assert_eq!(data(&events), ["a\u{FFFD}b"]);
    assert!(parser.is_empty());
}

#[test]
fn split_invalid_utf8_matches_lossy_decoding() {
    let cases: [&[u8]; 4] = [
        b"\xe2\x82x\xff",
        b"\xe2x\xff",
        b"\xf0\x9f\xa6x",
        b"\xe2\x82\xac\xffz",
    ];
    for bytes in cases {
        for split in 1..bytes.len() {
            let mut parser = SseParser::new();
            parser.append_utf8_bytes(&bytes[..split]);
            parser.append_utf8_bytes(&bytes[split..]);
            assert_eq!(parser.utf8_carry_len, 0);
            assert_eq!(parser.buf, String::from_utf8_lossy(bytes));
        }
    }
}

#[test]
fn parser_resumes_after_rejected_event() {
    let mut parser = SseParser::new();
    assert!(parser.push_bytes(b"junk\n\ndata: next\n\n").is_err());
    assert_eq!(data(&parser.push_bytes(b"").or_fail()), ["next"]);

    let result =
        parser.push_bytes_with(
            b"data: a\n\ndata: b\n\n",
            |_| Err::<ControlFlow<()>, ()>(()),
        );
    assert!(matches!(result, Err(SseCallbackError::Callback(()))));
    assert_eq!(data(&parser.push_bytes(b"").or_fail()), ["b"]);
}

#[test]
fn blank_lines_and_split_delimiter_keep_events() {
    let mut parser = SseParser::new();
    let events = parser
        .push_bytes(b"\n\ndata: a\n\ndata: b\n\ndata: c\n")
        .or_fail();
    assert_eq!(data(&events), ["a", "b"]);
    let events = parser.push_bytes(b"\n").or_fail();
    assert_eq!(data(&events), ["c"]);
}

#[test]
fn compaction_waits_for_a_large_consumed_prefix() {
    let mut parser = SseParser::new();
    parser.buf = "x".repeat(8192);
    parser.consume_prefix(4095);
    assert_eq!((parser.read_pos, parser.scan_offset), (4095, 4095));
    parser.consume_prefix(4096);
    assert_eq!((parser.read_pos, parser.buf.len()), (0, 4096));
    assert_eq!(parser.scan_offset, 0);

    let mut parser = SseParser::new();
    parser.buf = "x".repeat(10_000);
    parser.consume_prefix(4096);
    assert_eq!(parser.read_pos, 4096);
    parser.consume_prefix(10_000);
    assert_eq!(
        (parser.read_pos, parser.buf.len(), parser.scan_offset),
        (0, 0, 0)
    );
}

#[test]
fn parses_single_data_event() {
    let mut p = SseParser::new();
    let evs = p.push_str("data: hello\n\n").or_fail();
    assert_eq!(evs.len(), 1);
    assert_eq!(evs[0].data, "hello");
}

#[test]
fn parses_event_and_multiline_data() {
    let mut p = SseParser::new();
    let chunk = "event: delta\nid: 1\ndata: line1\ndata: line2\n\n";
    let evs = p.push_str(chunk).or_fail();
    assert_eq!(evs[0].event.as_deref(), Some("delta"));
    assert_eq!(evs[0].id.as_deref(), Some("1"));
    assert_eq!(evs[0].data, "line1\nline2");
}

#[test]
fn split_across_chunks() {
    let mut p = SseParser::new();
    assert!(p.push_str("data: a").or_fail().is_empty());
    let evs = p.push_str("\n\n").or_fail();
    assert_eq!(evs.len(), 1);
    assert_eq!(evs[0].data, "a");
}

#[test]
fn parses_multiple_events_from_one_chunk() {
    let mut p = SseParser::new();
    let evs = p
        .push_str("data: one\n\ndata: two\n\ndata: three")
        .or_fail();
    assert_eq!(evs.len(), 2);
    assert_eq!(evs[0].data, "one");
    assert_eq!(evs[1].data, "two");
    let final_event = p.push_str("\n\n").or_fail();
    assert_eq!(final_event.len(), 1);
    assert_eq!(final_event[0].data, "three");
}

/// Move the idle clock back without a sleep.
fn age(watch: &mut HeartbeatWatch, by: Duration) {
    watch.last_progress = watch.last_progress.checked_sub(by).or_fail();
}

#[test]
fn a_split_comment_does_not_reset_idle() {
    let mut parser = SseParser::new();
    let mut watch = HeartbeatWatch::with_tail(Duration::from_secs(10), Duration::from_secs(20));
    age(&mut watch, Duration::from_secs(5));
    let events = parser.push_str(": OPEN").or_fail();
    assert_eq!(
        watch.observe(&parser, &events, false),
        HeartbeatAction::Ignore
    );
    age(&mut watch, Duration::from_secs(5));
    let events = parser.push_str("ROUTER PROCESSING\n\n").or_fail();
    assert_eq!(
        watch.observe(&parser, &events, false),
        HeartbeatAction::Stall
    );
}

#[test]
fn model_bytes_reset_the_idle_window() {
    let mut parser = SseParser::new();
    let mut watch = HeartbeatWatch::with_tail(Duration::from_secs(10), Duration::from_secs(20));
    let partial = parser.push_str("data: {\"a\"").or_fail();
    assert_eq!(
        watch.observe(&parser, &partial, false),
        HeartbeatAction::Model
    );
    age(&mut watch, Duration::from_secs(10));
    let events = parser.push_str("\":1}\n\n").or_fail();
    assert_eq!(
        watch.observe(&parser, &events, false),
        HeartbeatAction::Model
    );
    let events = parser.push_str(": OPENROUTER PROCESSING\n\n").or_fail();
    assert_eq!(
        watch.observe(&parser, &events, false),
        HeartbeatAction::Ignore
    );
}

#[test]
fn comments_after_a_terminal_chunk_finish_the_stream() {
    let mut parser = SseParser::new();
    let mut watch = HeartbeatWatch::new(Duration::from_secs(20));
    let events = parser.push_str("data: {\"choices\":[]}\n\n").or_fail();
    assert_eq!(
        watch.observe(&parser, &events, false),
        HeartbeatAction::Model
    );
    age(&mut watch, STREAM_TAIL_GRACE);
    assert_eq!(watch.observe(&parser, &[], false), HeartbeatAction::Ignore);
    let events = parser.push_str(": OPENROUTER PROCESSING\n\n").or_fail();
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
        .or_fail();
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
        collected.extend(p.push_bytes(std::slice::from_ref(byte)).or_fail());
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
        .or_fail();
    assert!(outcome.stopped);
    assert!(outcome.saw_model_event);
    assert_eq!(seen, vec!["first", "second"]);

    let rest = p.push_bytes(b"").or_fail();
    assert_eq!(rest.len(), 1);
    assert_eq!(rest[0].data, "third");
}

#[test]
fn push_bytes_replaces_invalid_utf8_without_corrupting_following_text() {
    let mut p = SseParser::new();
    let chunk = b"data: ok\xff!\n\n";
    let evs = p.push_bytes(chunk).or_fail();
    assert_eq!(evs.len(), 1);
    assert_eq!(evs[0].data, "ok\u{FFFD}!");
}

#[test]
fn read_cursor_compacts_large_partial_stream_and_resets_cleanly() {
    let mut p = SseParser::new();
    let padding = "x".repeat(5000);
    // Chunk 1: complete 5000-byte event + start of a second incomplete event.
    let chunk1 = format!("data: {padding}\n\ndata: partial_");
    let evs1 = p.push_bytes(chunk1.as_bytes()).or_fail();
    assert_eq!(evs1.len(), 1);
    assert_eq!(evs1[0].data.len(), 5000);
    assert!(!p.is_empty());

    // Chunk 2: complete second event + trailing partial event.
    let chunk2 = format!("tail\n\ndata: {padding}\n\ndata: next");
    let evs2 = p.push_bytes(chunk2.as_bytes()).or_fail();
    assert_eq!(evs2.len(), 2);
    assert_eq!(evs2[0].data, "partial_tail");
    assert_eq!(evs2[1].data.len(), 5000);

    // Chunk 3: finish final event cleanly -> empty parser.
    let evs3 = p.push_bytes(b"_end\n\n").or_fail();
    assert_eq!(evs3.len(), 1);
    assert_eq!(evs3[0].data, "next_end");
    assert!(p.is_empty());
}

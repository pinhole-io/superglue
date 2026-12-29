#![no_main]

use std::convert::Infallible;
use std::ops::ControlFlow;

use fuzzkit::{ChunkedInput, assert_chunked_matches_whole};
use libfuzzer_sys::fuzz_target;
use superglue::http::{SseEvent, SseParser};

/// Events before the first parse error, and whether an error occurred.
fn collect<'a>(chunks: impl IntoIterator<Item = &'a [u8]>) -> (Vec<SseEvent>, bool) {
    let mut parser = SseParser::new();
    let mut events = Vec::new();
    for chunk in chunks {
        let result = parser.push_bytes_with(chunk, |event| {
            events.push(event.into_owned());
            Ok::<_, Infallible>(ControlFlow::Continue(()))
        });
        if result.is_err() {
            return (events, true);
        }
    }
    (events, false)
}

fuzz_target!(|data: &[u8]| {
    let Some(input) = ChunkedInput::split(data) else {
        return;
    };

    let mut parser = SseParser::new();
    for chunk in input.chunks() {
        let _ = parser.push_bytes(chunk);
    }

    assert_chunked_matches_whole(input.stream(), input.size(), |chunks| {
        collect(chunks.iter().copied())
    });
});

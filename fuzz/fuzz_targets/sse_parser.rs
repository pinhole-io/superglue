#![no_main]

use std::convert::Infallible;
use std::ops::ControlFlow;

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
    let Some((&size, stream)) = data.split_first() else {
        return;
    };
    let size = usize::from(size).max(1);

    let mut parser = SseParser::new();
    for chunk in stream.chunks(size) {
        let _ = parser.push_bytes(chunk);
    }

    assert_eq!(collect([stream]), collect(stream.chunks(size)));
});

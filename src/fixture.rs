//! Fixture assertions for tests and benches.
//!
//! A broken fixture stops the caller with a panic at the call site.

use std::fmt::Debug;

/// Take the value out of a fixture `Option` or `Result`.
pub trait Fixture {
    type Value;

    /// Return the value, or fail the caller.
    fn or_fail(self) -> Self::Value;

    /// Return the value, or fail the caller with `context`.
    fn or_fail_with(self, context: &str) -> Self::Value;
}

impl<T> Fixture for Option<T> {
    type Value = T;

    #[track_caller]
    fn or_fail(self) -> T {
        self.or_fail_with("fixture value is missing")
    }

    #[track_caller]
    fn or_fail_with(self, context: &str) -> T {
        match self {
            Some(value) => value,
            None => panic!("{context}"),
        }
    }
}

impl<T, E: Debug> Fixture for Result<T, E> {
    type Value = T;

    #[track_caller]
    fn or_fail(self) -> T {
        self.or_fail_with("fixture call failed")
    }

    #[track_caller]
    fn or_fail_with(self, context: &str) -> T {
        match self {
            Ok(value) => value,
            Err(err) => panic!("{context}: {err:?}"),
        }
    }
}

/// Take the expected error out of a `Result`.
pub trait FixtureError {
    type Error;

    /// Return the error, or fail the caller when the `Result` is `Ok`.
    fn err_or_fail(self) -> Self::Error;

    /// Return the error, or fail the caller with `context`.
    fn err_or_fail_with(self, context: &str) -> Self::Error;
}

impl<T: Debug, E> FixtureError for Result<T, E> {
    type Error = E;

    #[track_caller]
    fn err_or_fail(self) -> E {
        self.err_or_fail_with("expected an error")
    }

    #[track_caller]
    fn err_or_fail_with(self, context: &str) -> E {
        match self {
            Err(err) => err,
            Ok(value) => panic!("{context}: got {value:?}"),
        }
    }
}

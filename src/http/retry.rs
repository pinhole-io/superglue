use reqwest::StatusCode;

/// Retry attempts after the first failure (four tries in total).
pub const DEFAULT_MAX_RETRIES: u32 = 3;
/// First wait after a retryable failure.
pub const DEFAULT_INITIAL_INTERVAL_MS: u64 = 1_000;
/// Cap so the third wait is 6s (`1000 * 3^2` would otherwise be 9s).
pub const DEFAULT_MAX_INTERVAL_MS: u64 = 6_000;
/// Grows 1s → 3s → 6s (capped) with the default intervals.
pub const DEFAULT_MULTIPLIER: f64 = 3.0;

/// Retry policy for idempotent requests (GET) and retryable failures.
#[derive(Debug, Clone)]
pub struct RetryPolicy {
    pub max_retries: u32,
    pub initial_interval_ms: u64,
    pub max_interval_ms: u64,
    pub multiplier: f64,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_retries: DEFAULT_MAX_RETRIES,
            initial_interval_ms: DEFAULT_INITIAL_INTERVAL_MS,
            max_interval_ms: DEFAULT_MAX_INTERVAL_MS,
            multiplier: DEFAULT_MULTIPLIER,
        }
    }
}

impl RetryPolicy {
    /// Returns true for common transient HTTP status codes.
    #[must_use]
    pub fn is_retryable_status(status: StatusCode) -> bool {
        matches!(
            status.as_u16(),
            408 | 425 | 429 | 500 | 502 | 503 | 504 | 529
        )
    }

    /// Returns true when `reqwest` reports a connect error or timeout (no response).
    #[must_use]
    pub fn is_retryable_reqwest_error(err: &reqwest::Error) -> bool {
        // Connect errors are request errors.
        err.is_request() || err.is_timeout()
    }

    /// POST-safe: only transport-level failures (no response body), not generic request build errors.
    #[must_use]
    pub fn is_retryable_post_reqwest_error(err: &reqwest::Error) -> bool {
        err.is_timeout() || err.is_connect()
    }

    /// Status codes that are reasonable to retry for POST (rate limits and gateway overload).
    #[must_use]
    pub fn is_retryable_post_status(status: StatusCode) -> bool {
        matches!(status.as_u16(), 408 | 425 | 429 | 502 | 503 | 504 | 529)
    }

    /// Nth backoff delay in milliseconds after attempt `attempt_index` (0 = first retry wait).
    #[must_use]
    pub fn delay_ms_for_attempt(&self, attempt_index: u32) -> u64 {
        let exponent = i32::try_from(attempt_index).unwrap_or(i32::MAX);
        let base = self.initial_interval_ms as f64 * self.multiplier.powi(exponent);
        if base.is_nan() {
            return self.max_interval_ms;
        }
        // Cap in integer space: `f64` cannot represent every `u64` exactly.
        (base as u64).min(self.max_interval_ms)
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::fixture::{Fixture as _, FixtureError as _};
    use std::time::Duration;

    #[tokio::test]
    async fn transport_errors_follow_retry_policy() {
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(30))
            .build()
            .or_fail();

        let builder = client.get("not a url").send().await.err_or_fail();
        assert!(!RetryPolicy::is_retryable_reqwest_error(&builder));
        assert!(!RetryPolicy::is_retryable_post_reqwest_error(&builder));

        let closed = tokio::net::TcpListener::bind("127.0.0.1:0").await.or_fail();
        let closed_addr = closed.local_addr().or_fail();
        drop(closed);
        let connect = client
            .get(format!("http://{closed_addr}"))
            .send()
            .await
            .err_or_fail();
        assert!(connect.is_connect() && !connect.is_timeout());
        assert!(RetryPolicy::is_retryable_reqwest_error(&connect));
        assert!(RetryPolicy::is_retryable_post_reqwest_error(&connect));

        let silent = tokio::net::TcpListener::bind("127.0.0.1:0").await.or_fail();
        let timeout = client
            .get(format!("http://{}", silent.local_addr().or_fail()))
            .timeout(Duration::from_millis(100))
            .send()
            .await
            .err_or_fail();
        assert!(timeout.is_timeout() && !timeout.is_connect());
        assert!(RetryPolicy::is_retryable_reqwest_error(&timeout));
        assert!(RetryPolicy::is_retryable_post_reqwest_error(&timeout));

        let hangup = tokio::net::TcpListener::bind("127.0.0.1:0").await.or_fail();
        let hangup_addr = hangup.local_addr().or_fail();
        let server = tokio::spawn(async move {
            let (socket, _) = hangup.accept().await.or_fail();
            drop(socket);
        });
        let request = client
            .get(format!("http://{hangup_addr}"))
            .send()
            .await
            .err_or_fail();
        server.await.or_fail();
        assert!(request.is_request() && !request.is_connect() && !request.is_timeout());
        assert!(RetryPolicy::is_retryable_reqwest_error(&request));
        assert!(!RetryPolicy::is_retryable_post_reqwest_error(&request));
    }

    fn policy(initial_interval_ms: u64, max_interval_ms: u64, multiplier: f64) -> RetryPolicy {
        RetryPolicy {
            max_retries: DEFAULT_MAX_RETRIES,
            initial_interval_ms,
            max_interval_ms,
            multiplier,
        }
    }

    proptest! {
        #[test]
        fn delay_never_exceeds_max_interval(
            initial in any::<u64>(),
            max in any::<u64>(),
            multiplier in 0.0f64..1e6,
            attempt in any::<u32>(),
        ) {
            prop_assert!(policy(initial, max, multiplier).delay_ms_for_attempt(attempt) <= max);
        }

        #[test]
        fn growing_backoff_is_monotonic(
            initial in 0u64..10_000,
            max in 0u64..1_000_000,
            multiplier in 1.0f64..8.0,
            attempt in prop_oneof![0u32..64, 0u32..u32::MAX],
        ) {
            let policy = policy(initial, max, multiplier);
            prop_assert!(
                policy.delay_ms_for_attempt(attempt + 1) >= policy.delay_ms_for_attempt(attempt)
            );
        }

        #[test]
        fn non_finite_multiplier_stays_capped(
            initial in any::<u64>(),
            max in any::<u64>(),
            multiplier in prop_oneof![Just(f64::NAN), Just(f64::INFINITY), Just(f64::NEG_INFINITY)],
            attempt in any::<u32>(),
        ) {
            prop_assert!(policy(initial, max, multiplier).delay_ms_for_attempt(attempt) <= max);
        }
    }

    #[test]
    fn zero_initial_interval_with_infinite_growth_stays_capped() {
        let policy = policy(0, 13_024_910_092_735_491, 295_067.858_207_669_87);
        assert_eq!(policy.delay_ms_for_attempt(57), 13_024_910_092_735_491);
    }

    #[test]
    fn nan_multiplier_stays_capped() {
        let policy = policy(0, 9_552_513_964_619_003, f64::NAN);
        assert_eq!(policy.delay_ms_for_attempt(1), 9_552_513_964_619_003);
    }

    #[test]
    fn attempt_beyond_i32_keeps_growing_backoff() {
        let policy = policy(100, 250, 2.0);
        assert_eq!(policy.delay_ms_for_attempt(u32::MAX), 250);
    }

    #[test]
    fn retryable_statuses() {
        assert!(RetryPolicy::is_retryable_status(
            StatusCode::SERVICE_UNAVAILABLE
        ));
        assert!(RetryPolicy::is_retryable_status(
            StatusCode::TOO_MANY_REQUESTS
        ));
        assert!(!RetryPolicy::is_retryable_status(StatusCode::BAD_REQUEST));
        assert!(!RetryPolicy::is_retryable_post_status(
            StatusCode::BAD_REQUEST
        ));
        assert!(RetryPolicy::is_retryable_status(
            StatusCode::from_u16(529).or_fail_with("529")
        ));
        assert!(RetryPolicy::is_retryable_post_status(
            StatusCode::from_u16(529).or_fail_with("529")
        ));
    }

    #[test]
    fn backoff_grows_and_caps() {
        let p = RetryPolicy {
            max_retries: 5,
            initial_interval_ms: 100,
            max_interval_ms: 250,
            multiplier: 2.0,
        };
        assert_eq!(p.delay_ms_for_attempt(0), 100);
        assert_eq!(p.delay_ms_for_attempt(1), 200);
        assert_eq!(p.delay_ms_for_attempt(2), 250);
    }

    #[test]
    fn default_backoff_is_one_three_six_seconds() {
        let p = RetryPolicy::default();
        assert_eq!(p.max_retries, 3);
        assert_eq!(p.delay_ms_for_attempt(0), 1_000);
        assert_eq!(p.delay_ms_for_attempt(1), 3_000);
        assert_eq!(p.delay_ms_for_attempt(2), 6_000);
        assert_eq!(p.delay_ms_for_attempt(3), 6_000);
    }
}

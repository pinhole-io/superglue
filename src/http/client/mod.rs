//! Async HTTP client with optional rate limiting, retries on GET, and JSON POST.

use std::time::{Duration, Instant};
use std::{pin::Pin, sync::Arc};

use bytes::Bytes;
use futures_util::{Stream, StreamExt};
#[cfg(test)]
use reqwest::StatusCode;
use reqwest::header::HeaderMap;
use reqwest::{Client, RequestBuilder};
use serde_json::Value;
use tokio::time::sleep;
use tracing::warn;

use crate::http::error::{Error, StreamTimeoutPhase};
use crate::http::rate_limit::{DirectRateLimiter, direct_per_second};
use crate::http::retry::RetryPolicy;
use crate::providers::{RateLimitKey, RateLimitRegistry};

mod acquire;
mod body;
mod post;

/// One multipart upload: extra text fields plus a single file part.
pub struct MultipartUpload<'a> {
    /// Destination URL.
    pub url: &'a str,
    /// Request headers.
    pub headers: &'a [(&'a str, &'a str)],
    /// Extra text fields.
    pub fields: &'a [(&'a str, &'a str)],
    /// File name sent in the multipart part.
    pub filename: &'a str,
    /// File bytes.
    pub file_bytes: Bytes,
    /// MIME type of the file part.
    pub mime: &'a str,
    /// Optional per-key rate limit.
    pub rate_limit_key: Option<RateLimitKey>,
}

/// Configuration for [`HttpClient`].
#[derive(Debug, Clone)]
pub struct ClientConfig {
    /// Total timeout per attempt for non-streaming requests.
    pub timeout: Duration,
    /// TCP connection timeout.
    pub connect_timeout: Duration,
    /// Maximum time to wait for the response headers and first body chunk.
    pub stream_first_byte_timeout: Duration,
    /// Maximum time between body chunks after a stream produces its first chunk.
    pub stream_idle_timeout: Duration,
    /// Hard deadline for reading a non-2xx error response body. Kept short so a
    /// server that sends error headers then stalls can't hold the connection for
    /// the full LLM `timeout` (which can be 600s).
    pub error_body_timeout: Duration,
    pub user_agent: String,
    pub retry: RetryPolicy,
    /// When set, every request waits for this per-second quota first (legacy global bucket).
    pub quota_per_second: Option<std::num::NonZeroU32>,
    /// Per-API-key rate limits (preferred when set).
    pub rate_limit_registry: Option<Arc<RateLimitRegistry>>,
    /// Maximum number of idle keep-alive connections per host retained in the
    /// pool. Maps directly to `reqwest::ClientBuilder::pool_max_idle_per_host`.
    /// Default: 50 (aligned with gluellm httpx pool keepalive sizing).
    pub pool_max_idle_per_host: usize,
    /// How long an idle connection is kept alive before being evicted from the
    /// pool. `None` uses reqwest's default (90 s). Maps to
    /// `reqwest::ClientBuilder::pool_idle_timeout`.
    pub pool_idle_timeout: Option<Duration>,
}

impl Default for ClientConfig {
    fn default() -> Self {
        Self {
            timeout: Duration::from_secs(60),
            connect_timeout: Duration::from_secs(30),
            stream_first_byte_timeout: Duration::from_secs(60),
            stream_idle_timeout: Duration::from_secs(60),
            error_body_timeout: Duration::from_secs(5),
            user_agent: format!("superglue/{}", env!("CARGO_PKG_VERSION")),
            retry: RetryPolicy::default(),
            quota_per_second: None,
            rate_limit_registry: None,
            pool_max_idle_per_host: 50,
            pool_idle_timeout: None,
        }
    }
}

impl ClientConfig {
    /// Timeouts suited for LLM streaming (reasoning models may not emit bytes for minutes).
    ///
    /// Attaches the process-wide rate-limit registry so TypeSafe calls share one QPS bucket.
    pub fn for_llm() -> Self {
        Self {
            timeout: Duration::from_secs(600),
            stream_first_byte_timeout: Duration::from_secs(600),
            stream_idle_timeout: Duration::from_secs(180),
            rate_limit_registry: Some(RateLimitRegistry::shared()),
            ..Self::default()
        }
    }
}

/// Thin `reqwest` wrapper with optional [`Governor`](governor)-style QPS cap, GET retries, and JSON POST.
#[derive(Clone)]
pub struct HttpClient {
    inner: Client,
    /// Retained so callers can inspect current timeout values and create
    /// derived clients via [`clone_with_timeouts`](Self::clone_with_timeouts).
    pub config: ClientConfig,
    limiter: Option<Arc<DirectRateLimiter>>,
    rate_limit_registry: Option<Arc<RateLimitRegistry>>,
}

/// Apply first-byte and inter-chunk deadlines without imposing a total stream lifetime.
fn timeout_stream<S>(
    stream: S,
    first_byte_deadline: Instant,
    idle_timeout: Duration,
) -> Pin<Box<dyn Stream<Item = Result<Bytes, Error>> + Send>>
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static,
{
    let stream = Box::pin(stream);
    Box::pin(futures_util::stream::unfold(
        Some((stream, true)),
        move |state| async move {
            let (mut stream, first) = state?;
            let limit = if first {
                first_byte_deadline.saturating_duration_since(Instant::now())
            } else {
                idle_timeout
            };
            match tokio::time::timeout(limit, stream.next()).await {
                Ok(Some(Ok(bytes))) => Some((Ok(bytes), Some((stream, false)))),
                Ok(Some(Err(error))) => Some((Err(error.into()), None)),
                Ok(None) => None,
                Err(_) => Some((
                    Err(Error::StreamTimeout {
                        phase: if first {
                            StreamTimeoutPhase::FirstByte
                        } else {
                            StreamTimeoutPhase::Idle
                        },
                    }),
                    None,
                )),
            }
        },
    ))
}

/// Parse `Retry-After` as a delay in seconds (common for 429). Caps at 10 minutes. HTTP-date form is ignored.
fn parse_retry_after(headers: &HeaderMap) -> Option<Duration> {
    let raw = headers
        .get(reqwest::header::RETRY_AFTER)
        .or_else(|| headers.get("retry-after"))?;
    let s = raw.to_str().ok()?.trim();
    let secs = s.parse::<u64>().ok()?;
    Some(Duration::from_secs(secs.min(600)))
}

fn url_host(url: &str) -> String {
    reqwest::Url::parse(url)
        .ok()
        .and_then(|parsed| parsed.host_str().map(str::to_string))
        .unwrap_or_else(|| "[invalid-url]".to_string())
}

/// Extra detail for transport / status errors so logs are not just "error sending request".
fn warn_http_retry(kind: &'static str, url: &str, attempt: u32, delay_ms: u64, err: &Error) {
    match err {
        Error::Reqwest(re) => {
            warn!(
                kind,
                host = %url_host(url),
                attempt,
                delay_ms,
                error = %err,
                reqwest_timeout = re.is_timeout(),
                reqwest_connect = re.is_connect(),
                reqwest_decode = re.is_decode(),
                http_status = ?re.status(),
                "retrying HTTP request"
            );
        }
        Error::Unsuccessful {
            status,
            preview,
            len,
            ..
        } => {
            let preview_short: String = preview.chars().take(160).collect();
            warn!(
                kind,
                host = %url_host(url),
                attempt,
                delay_ms,
                error = %err,
                http_status = %status,
                response_len = *len,
                response_preview = %preview_short,
                "retrying HTTP request"
            );
        }
        _ => {
            warn!(
                kind,
                host = %url_host(url),
                attempt,
                delay_ms,
                error = %err,
                "retrying HTTP request"
            );
        }
    }
}

fn retry_delay_ms(policy: &RetryPolicy, attempt: u32, err: &Error) -> u64 {
    let base = policy.delay_ms_for_attempt(attempt);
    let from_server = err
        .retry_after_hint()
        .map(|d| d.as_millis().min(600_000) as u64);
    let mut ms = from_server.unwrap_or(base).max(base);
    ms = ms.saturating_add(((attempt as u64).wrapping_mul(31)) % 50);
    ms
}

#[cfg(test)]
mod tests;

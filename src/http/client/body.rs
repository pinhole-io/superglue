use super::*;

impl HttpClient {
    /// GET with optional extra headers (e.g. `Accept: text/event-stream`).
    pub async fn get_with_headers(
        &self,
        url: &str,
        headers: Option<&[(&str, &str)]>,
    ) -> Result<Bytes, Error> {
        let mut attempt: u32 = 0;
        loop {
            self.acquire_limiter().await;
            let mut req = self.inner.get(url).timeout(self.config.timeout);
            if let Some(h) = headers {
                for (k, v) in h {
                    req = req.header(*k, *v);
                }
            }
            match Self::send_buffered(req).await {
                Ok(b) => return Ok(b),
                Err(e) => {
                    if e.is_retryable() && attempt < self.config.retry.max_retries {
                        let delay = retry_delay_ms(&self.config.retry, attempt, &e);
                        warn_http_retry("GET", url, attempt, delay, &e);
                        sleep(Duration::from_millis(delay)).await;
                        attempt += 1;
                        continue;
                    }
                    if e.is_retryable() {
                        return Err(Self::retries_exhausted("GET", url, e, attempt));
                    }
                    return Err(e);
                }
            }
        }
    }

    pub(super) fn retries_exhausted(
        kind: &'static str,
        url: &str,
        last: Error,
        attempts_used: u32,
    ) -> Error {
        let attempts = attempts_used.saturating_add(1);
        let status = last.status();
        let preview = last.provider_message().unwrap_or_else(|| last.to_string());
        warn!(
            kind,
            host = %url_host(url),
            attempts,
            http_status = ?status,
            response_preview = %preview,
            "HTTP retry budget exhausted"
        );
        Error::RetriesExhausted {
            attempts,
            last: Box::new(last),
        }
    }

    pub(super) async fn send_buffered(req: RequestBuilder) -> Result<Bytes, Error> {
        let resp = req.send().await?;
        let status = resp.status();
        let retry_after = parse_retry_after(resp.headers());
        if status.is_success() {
            Ok(resp.bytes().await?)
        } else {
            let body = resp.bytes().await.unwrap_or_default();
            Err(Error::unsuccessful(status, &body, retry_after))
        }
    }

    /// Read an error-response body under a hard deadline. A server that sends
    /// non-2xx headers then stalls must not be able to hang a streaming call,
    /// since per-attempt reqwest timeouts no longer cover stream paths.
    pub(super) async fn read_error_body(
        resp: reqwest::Response,
        timeout: Duration,
    ) -> (Bytes, bool) {
        match tokio::time::timeout(timeout, resp.bytes()).await {
            Ok(Ok(body)) => (body, false),
            Ok(Err(_)) | Err(_) => (Bytes::new(), true),
        }
    }

    pub(super) fn apply_json_headers_and_body(
        mut req: RequestBuilder,
        headers: &[(&str, &str)],
        body: Bytes,
    ) -> RequestBuilder {
        let mut has_content_type = false;
        for (k, v) in headers {
            if k.eq_ignore_ascii_case("content-type") {
                has_content_type = true;
            }
            req = req.header(*k, *v);
        }
        if !has_content_type {
            req = req.header(reqwest::header::CONTENT_TYPE, "application/json");
        }
        req.body(body)
    }
}

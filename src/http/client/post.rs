use super::*;

impl HttpClient {
    /// `POST` with JSON body. Retries only [`Error::is_retryable_post`] (transport + 429/502/503/504),
    /// not arbitrary 5xx, to reduce duplicate side effects on non-idempotent requests.
    pub async fn post_json(&self, url: &str, body: &Value) -> Result<Value, Error> {
        self.post_json_with_headers(url, body, &[], None).await
    }

    /// `POST` with JSON body and extra headers (e.g. `Authorization`, `OpenAI-Organization`).
    pub async fn post_json_with_headers(
        &self,
        url: &str,
        body: &Value,
        headers: &[(&str, &str)],
        rate_limit_key: Option<RateLimitKey>,
    ) -> Result<Value, Error> {
        let encoded =
            Bytes::from(serde_json::to_vec(body).map_err(|e| Error::InvalidJson(e.to_string()))?);
        self.post_json_bytes_with_headers(url, encoded, headers, rate_limit_key)
            .await
    }

    /// `POST` with pre-serialized JSON bytes and extra headers.
    pub(crate) async fn post_json_bytes_with_headers(
        &self,
        url: &str,
        body: Bytes,
        headers: &[(&str, &str)],
        rate_limit_key: Option<RateLimitKey>,
    ) -> Result<Value, Error> {
        let bytes = self
            .post_json_bytes_raw_with_headers(url, body, headers, rate_limit_key)
            .await?;
        serde_json::from_slice(&bytes).map_err(|e| Error::InvalidJson(e.to_string()))
    }

    /// `POST` with pre-serialized JSON bytes and extra headers, returning the raw response body.
    pub(crate) async fn post_json_bytes_raw_with_headers(
        &self,
        url: &str,
        body: Bytes,
        headers: &[(&str, &str)],
        rate_limit_key: Option<RateLimitKey>,
    ) -> Result<Bytes, Error> {
        let mut attempt: u32 = 0;
        loop {
            self.acquire_rate_limit(rate_limit_key).await;
            let req = Self::apply_json_headers_and_body(
                self.inner.post(url).timeout(self.config.timeout),
                headers,
                body.clone(),
            );
            match Self::send_json_raw_body(req).await {
                Ok(bytes) => return Ok(bytes),
                Err(e) => {
                    if e.is_retryable_post() && attempt < self.config.retry.max_retries {
                        let delay = retry_delay_ms(&self.config.retry, attempt, &e);
                        warn_http_retry("POST_JSON", url, attempt, delay, &e);
                        sleep(Duration::from_millis(delay)).await;
                        attempt += 1;
                        continue;
                    }
                    if e.is_retryable_post() {
                        return Err(Self::retries_exhausted("POST_JSON", url, e, attempt));
                    }
                    return Err(e);
                }
            }
        }
    }

    /// `POST` with JSON body and extra headers, returning the response body as a raw byte stream.
    ///
    /// Use this for `stream: true` requests (Server-Sent Events). No retries are performed after
    /// the connection is established; only the initial `send()` is guarded by the limiter.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsuccessful`] immediately on non-2xx status (body preview is buffered).
    pub async fn post_json_stream_with_headers(
        &self,
        url: &str,
        body: &Value,
        headers: &[(&str, &str)],
        rate_limit_key: Option<RateLimitKey>,
    ) -> Result<impl Stream<Item = Result<Bytes, Error>> + Send + use<>, Error> {
        let encoded =
            Bytes::from(serde_json::to_vec(body).map_err(|e| Error::InvalidJson(e.to_string()))?);
        self.post_json_bytes_stream_with_headers(url, encoded, headers, rate_limit_key)
            .await
    }

    /// `POST` with pre-serialized JSON bytes and extra headers, returning a raw byte stream.
    pub(crate) async fn post_json_bytes_stream_with_headers(
        &self,
        url: &str,
        body: Bytes,
        headers: &[(&str, &str)],
        rate_limit_key: Option<RateLimitKey>,
    ) -> Result<impl Stream<Item = Result<Bytes, Error>> + Send + use<>, Error> {
        let mut attempt: u32 = 0;
        loop {
            self.acquire_rate_limit(rate_limit_key).await;
            let first_byte_deadline = Instant::now() + self.config.stream_first_byte_timeout;
            let req =
                Self::apply_json_headers_and_body(self.inner.post(url), headers, body.clone());
            let resp = tokio::time::timeout(self.config.stream_first_byte_timeout, req.send())
                .await
                .map_err(|_| Error::StreamTimeout {
                    phase: StreamTimeoutPhase::FirstByte,
                })??;
            let status = resp.status();
            let retry_after = parse_retry_after(resp.headers());
            if !status.is_success() {
                let (body_bytes, body_read_timed_out) =
                    Self::read_error_body(resp, self.config.error_body_timeout).await;
                let err = Error::unsuccessful(status, &body_bytes, retry_after);
                if err.is_retryable_post() && attempt < self.config.retry.max_retries {
                    let delay = retry_delay_ms(&self.config.retry, attempt, &err);
                    warn_http_retry("POST_STREAM", url, attempt, delay, &err);
                    sleep(Duration::from_millis(delay)).await;
                    attempt += 1;
                    continue;
                }
                if err.is_retryable_post() {
                    return Err(Self::retries_exhausted("POST_STREAM", url, err, attempt));
                }
                warn!(
                    status = %status,
                    host = %url_host(url),
                    body_len = body_bytes.len(),
                    body_read_timed_out,
                    "POST stream request failed (non-success status)"
                );
                return Err(err);
            }
            return Ok(timeout_stream(
                resp.bytes_stream(),
                first_byte_deadline,
                self.config.stream_idle_timeout,
            ));
        }
    }

    /// `POST` multipart form with extra text fields plus one file part.
    pub async fn post_multipart_with_fields(
        &self,
        upload: MultipartUpload<'_>,
    ) -> Result<Value, Error> {
        let MultipartUpload {
            url,
            headers,
            fields,
            filename,
            file_bytes,
            mime,
            rate_limit_key,
        } = upload;
        let file_len = file_bytes.len() as u64;
        let mut attempt: u32 = 0;
        loop {
            self.acquire_rate_limit(rate_limit_key).await;
            let part = reqwest::multipart::Part::stream_with_length(
                reqwest::Body::from(file_bytes.clone()),
                file_len,
            )
            .file_name(filename.to_string())
            .mime_str(mime)
            .map_err(|e| Error::InvalidJson(e.to_string()))?;
            let mut form = reqwest::multipart::Form::new();
            for (name, value) in fields {
                form = form.text((*name).to_string(), (*value).to_string());
            }
            form = form.part("file", part);
            let mut req = self
                .inner
                .post(url)
                .timeout(self.config.timeout)
                .multipart(form);
            for (k, v) in headers {
                req = req.header(*k, *v);
            }
            match Self::send_json_body(req).await {
                Ok(v) => return Ok(v),
                Err(e) => {
                    if e.is_retryable_post() && attempt < self.config.retry.max_retries {
                        let delay = retry_delay_ms(&self.config.retry, attempt, &e);
                        warn_http_retry("POST_MULTIPART", url, attempt, delay, &e);
                        sleep(Duration::from_millis(delay)).await;
                        attempt += 1;
                        continue;
                    }
                    if e.is_retryable_post() {
                        return Err(Self::retries_exhausted("POST_MULTIPART", url, e, attempt));
                    }
                    return Err(e);
                }
            }
        }
    }

    /// `POST` multipart form (e.g. file uploads). Retries like [`Self::post_json_with_headers`].
    pub async fn post_multipart(
        &self,
        url: &str,
        headers: &[(&str, &str)],
        purpose: &str,
        filename: &str,
        file_bytes: Vec<u8>,
        rate_limit_key: Option<RateLimitKey>,
    ) -> Result<Value, Error> {
        let file_bytes = Bytes::from(file_bytes);
        let file_len = file_bytes.len() as u64;
        let mut attempt: u32 = 0;
        loop {
            self.acquire_rate_limit(rate_limit_key).await;
            let part = reqwest::multipart::Part::stream_with_length(
                reqwest::Body::from(file_bytes.clone()),
                file_len,
            )
            .file_name(filename.to_string())
            .mime_str("application/octet-stream")
            .map_err(|e| Error::InvalidJson(e.to_string()))?;
            let form = reqwest::multipart::Form::new()
                .text("purpose", purpose.to_string())
                .part("file", part);
            let mut req = self
                .inner
                .post(url)
                .timeout(self.config.timeout)
                .multipart(form);
            for (k, v) in headers {
                req = req.header(*k, *v);
            }
            match Self::send_json_body(req).await {
                Ok(v) => return Ok(v),
                Err(e) => {
                    if e.is_retryable_post() && attempt < self.config.retry.max_retries {
                        let delay = retry_delay_ms(&self.config.retry, attempt, &e);
                        warn_http_retry("POST_MULTIPART", url, attempt, delay, &e);
                        sleep(Duration::from_millis(delay)).await;
                        attempt += 1;
                        continue;
                    }
                    if e.is_retryable_post() {
                        return Err(Self::retries_exhausted("POST_MULTIPART", url, e, attempt));
                    }
                    return Err(e);
                }
            }
        }
    }

    pub(super) async fn send_json_raw_body(req: RequestBuilder) -> Result<Bytes, Error> {
        let resp = req.send().await?;
        let status = resp.status();
        let retry_after = parse_retry_after(resp.headers());
        let bytes = resp.bytes().await?;
        if !status.is_success() {
            return Err(Error::unsuccessful(status, &bytes, retry_after));
        }
        Ok(bytes)
    }

    pub(super) async fn send_json_body(req: RequestBuilder) -> Result<Value, Error> {
        let bytes = Self::send_json_raw_body(req).await?;
        serde_json::from_slice(&bytes).map_err(|e| Error::InvalidJson(e.to_string()))
    }
}

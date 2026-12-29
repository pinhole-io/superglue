use super::*;

impl HttpClient {
    /// Build a client from configuration.
    ///
    /// # Errors
    ///
    /// Returns `Error::Reqwest` if the underlying `reqwest::Client` fails to construct.
    pub fn new(config: ClientConfig) -> Result<Self, Error> {
        Self::build(config, true)
    }

    /// Build a client that does not follow redirects.
    ///
    /// Proxy upstreams use this so a `302` cannot move a stored bearer token.
    pub fn new_without_redirects(config: ClientConfig) -> Result<Self, Error> {
        Self::build(config, false)
    }

    pub(super) fn build(config: ClientConfig, follow_redirects: bool) -> Result<Self, Error> {
        let mut builder = Client::builder()
            .connect_timeout(config.connect_timeout)
            .user_agent(config.user_agent.clone())
            .pool_max_idle_per_host(config.pool_max_idle_per_host)
            .tcp_nodelay(true)
            .tcp_keepalive(Duration::from_secs(60))
            .http2_keep_alive_interval(Some(Duration::from_secs(30)))
            .http2_keep_alive_while_idle(true);
        if !follow_redirects {
            builder = builder.redirect(reqwest::redirect::Policy::none());
        }
        if let Some(idle_timeout) = config.pool_idle_timeout {
            builder = builder.pool_idle_timeout(idle_timeout);
        }
        let inner = builder.build()?;
        let limiter = config.quota_per_second.map(direct_per_second);
        let rate_limit_registry = config.rate_limit_registry.clone();
        Ok(Self {
            inner,
            config,
            limiter,
            rate_limit_registry,
        })
    }

    /// Return a new `HttpClient` with overridden request timeouts.
    ///
    /// The underlying `reqwest::Client` is cloned, so the connection pool remains shared.
    /// `connect_timeout` is retained in the derived configuration, but reqwest applies the
    /// connection timeout when the shared client is built.
    ///
    /// The `Result` return type is retained for API compatibility. Cloning the client is infallible.
    pub fn clone_with_timeouts(
        &self,
        timeout: Duration,
        connect_timeout: Duration,
    ) -> Result<Self, Error> {
        let mut config = self.config.clone();
        config.timeout = timeout;
        config.connect_timeout = connect_timeout;
        Ok(Self {
            inner: self.inner.clone(),
            config,
            limiter: self.limiter.clone(),
            rate_limit_registry: self.rate_limit_registry.clone(),
        })
    }

    pub(super) async fn acquire_rate_limit(&self, key: Option<RateLimitKey>) {
        if let (Some(reg), Some(k)) = (&self.rate_limit_registry, key) {
            reg.acquire(k).await;
        } else if let Some(lim) = &self.limiter {
            lim.until_ready().await;
        }
    }

    pub(super) async fn acquire_limiter(&self) {
        self.acquire_rate_limit(None).await;
    }

    /// GET and buffer the full body. Retries retryable statuses and transport errors per [`RetryPolicy`].
    ///
    /// # Errors
    ///
    /// See [`Error`]. After exhausting retries on a retryable error, returns [`Error::RetriesExhausted`].
    pub async fn get(&self, url: &str) -> Result<Bytes, Error> {
        self.get_with_headers(url, None).await
    }

    /// GET and stream body chunks. Only the initial `send()` is performed once; non-success status
    /// returns an error before streaming. (Retries after partial body are not attempted.)
    ///
    /// # Errors
    ///
    /// Returns immediately on non-success status with body sample in [`Error::Unsuccessful`].
    pub async fn get_stream(
        &self,
        url: &str,
    ) -> Result<impl Stream<Item = Result<Bytes, Error>> + Send + use<>, Error> {
        self.acquire_limiter().await;
        let first_byte_deadline = Instant::now() + self.config.stream_first_byte_timeout;
        let resp = tokio::time::timeout(
            self.config.stream_first_byte_timeout,
            self.inner.get(url).send(),
        )
        .await
        .map_err(|_| Error::StreamTimeout {
            phase: StreamTimeoutPhase::FirstByte,
        })??;
        let status = resp.status();
        let retry_after = parse_retry_after(resp.headers());
        if !status.is_success() {
            let (body, body_read_timed_out) =
                Self::read_error_body(resp, self.config.error_body_timeout).await;
            if body_read_timed_out {
                warn!(
                    status = %status,
                    host = %url_host(url),
                    "GET stream error response body read timed out"
                );
            }
            return Err(Error::unsuccessful(status, &body, retry_after));
        }
        Ok(timeout_stream(
            resp.bytes_stream(),
            first_byte_deadline,
            self.config.stream_idle_timeout,
        ))
    }
}

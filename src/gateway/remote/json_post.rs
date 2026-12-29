use super::*;

impl RemoteClient {
    /// Connect to a remote gateway admin API.
    pub fn new(url: &str, master_key: &str) -> GatewayResult<Self> {
        let base_url = url.trim_end_matches('/').to_string();
        if base_url.is_empty() {
            return Err(GatewayError::Internal("gateway URL is empty".into()));
        }
        if master_key.is_empty() {
            return Err(GatewayError::Internal(
                "master key is required for remote gateway commands".into(),
            ));
        }
        let http = Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .map_err(|e| GatewayError::Internal(format!("HTTP client: {e}")))?;
        Ok(Self {
            base_url,
            master_key: SecretString::from(master_key.to_string()),
            http,
        })
    }

    pub(super) fn auth_header(&self) -> String {
        format!("Bearer {}", self.master_key.expose_secret())
    }

    pub(super) async fn get_json<T: DeserializeOwned>(&self, path: &str) -> GatewayResult<T> {
        let resp = self
            .http
            .get(format!("{}{path}", self.base_url))
            .header("X-Superglue-Key", self.auth_header())
            .send()
            .await
            .map_err(|e| GatewayError::Internal(format!("request failed: {e}")))?;
        parse_json(resp).await
    }

    pub(super) async fn post_json<T: DeserializeOwned, B: serde::Serialize>(
        &self,
        path: &str,
        body: &B,
    ) -> GatewayResult<T> {
        let resp = self
            .http
            .post(format!("{}{path}", self.base_url))
            .header("X-Superglue-Key", self.auth_header())
            .json(body)
            .send()
            .await
            .map_err(|e| GatewayError::Internal(format!("request failed: {e}")))?;
        parse_json(resp).await
    }

    pub(super) async fn patch_json<T: DeserializeOwned, B: serde::Serialize>(
        &self,
        path: &str,
        body: &B,
    ) -> GatewayResult<T> {
        let resp = self
            .http
            .patch(format!("{}{path}", self.base_url))
            .header("X-Superglue-Key", self.auth_header())
            .json(body)
            .send()
            .await
            .map_err(|e| GatewayError::Internal(format!("request failed: {e}")))?;
        parse_json(resp).await
    }

    pub(super) async fn delete(&self, path: &str) -> GatewayResult<()> {
        let resp = self
            .http
            .delete(format!("{}{path}", self.base_url))
            .header("X-Superglue-Key", self.auth_header())
            .send()
            .await
            .map_err(|e| GatewayError::Internal(format!("request failed: {e}")))?;
        if resp.status().is_success() {
            Ok(())
        } else {
            let status = resp.status();
            let message = error_message(resp).await;
            Err(GatewayError::Internal(format!("HTTP {status}: {message}")))
        }
    }
}

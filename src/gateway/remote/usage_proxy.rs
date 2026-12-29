use super::*;

impl RemoteClient {
    pub async fn list_usage(
        &self,
        user_id: Option<&str>,
        key_id: Option<&str>,
        limit: u32,
    ) -> GatewayResult<Vec<UsageRecord>> {
        let mut req = self
            .http
            .get(format!("{}/v1/usage", self.base_url))
            .header("X-Superglue-Key", self.auth_header())
            .query(&[("limit", limit.to_string())]);
        if let Some(user_id) = user_id {
            req = req.query(&[("user_id", user_id)]);
        }
        if let Some(key_id) = key_id {
            req = req.query(&[("key_id", key_id)]);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| GatewayError::Internal(format!("request failed: {e}")))?;
        let parsed: UsageResponse = parse_json(resp).await?;
        Ok(parsed.usage)
    }

    pub async fn prune_zero_cost_usage(&self) -> GatewayResult<serde_json::Value> {
        let resp = self
            .http
            .delete(format!("{}/v1/usage/zero-cost", self.base_url))
            .header("X-Superglue-Key", self.auth_header())
            .send()
            .await
            .map_err(|e| GatewayError::Internal(format!("request failed: {e}")))?;
        parse_json(resp).await
    }

    pub async fn usage_summary(
        &self,
        user_id: Option<&str>,
        key_id: Option<&str>,
        from: Option<&str>,
        to: Option<&str>,
        group_by: &str,
    ) -> GatewayResult<crate::gateway::db::UsageSummary> {
        let mut req = self
            .http
            .get(format!("{}/v1/usage/summary", self.base_url))
            .header("X-Superglue-Key", self.auth_header())
            .query(&[("group_by", group_by.to_string())]);
        if let Some(user_id) = user_id {
            req = req.query(&[("user_id", user_id)]);
        }
        if let Some(key_id) = key_id {
            req = req.query(&[("key_id", key_id)]);
        }
        if let Some(from) = from {
            req = req.query(&[("from", from)]);
        }
        if let Some(to) = to {
            req = req.query(&[("to", to)]);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| GatewayError::Internal(format!("request failed: {e}")))?;
        parse_json(resp).await
    }

    pub async fn create_proxy_provider(
        &self,
        slug: &str,
        label: Option<&str>,
        base_url: &str,
        api_key: Option<&str>,
        enabled: bool,
    ) -> GatewayResult<ProxyProviderRecord> {
        #[derive(serde::Serialize)]
        struct Body<'a> {
            slug: &'a str,
            #[serde(skip_serializing_if = "Option::is_none")]
            label: Option<&'a str>,
            base_url: &'a str,
            #[serde(skip_serializing_if = "Option::is_none")]
            api_key: Option<&'a str>,
            enabled: bool,
        }
        self.post_json(
            "/v1/proxy-providers",
            &Body {
                slug,
                label,
                base_url,
                api_key,
                enabled,
            },
        )
        .await
    }

    pub async fn list_proxy_providers(&self) -> GatewayResult<Vec<ProxyProviderRecord>> {
        #[derive(Deserialize)]
        struct Response {
            providers: Vec<ProxyProviderRecord>,
        }
        let parsed: Response = self.get_json("/v1/proxy-providers").await?;
        Ok(parsed.providers)
    }

    pub async fn update_proxy_provider(
        &self,
        slug: &str,
        label: Option<&str>,
        base_url: Option<&str>,
        api_key: Option<&str>,
        enabled: Option<bool>,
    ) -> GatewayResult<ProxyProviderRecord> {
        #[derive(serde::Serialize)]
        struct Body<'a> {
            #[serde(skip_serializing_if = "Option::is_none")]
            label: Option<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            base_url: Option<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            api_key: Option<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            enabled: Option<bool>,
        }
        self.patch_json(
            &format!("/v1/proxy-providers/{slug}"),
            &Body {
                label,
                base_url,
                api_key,
                enabled,
            },
        )
        .await
    }

    pub async fn delete_proxy_provider(&self, slug: &str) -> GatewayResult<String> {
        #[derive(Deserialize)]
        struct Deleted {
            deleted: String,
        }
        let resp = self
            .http
            .delete(format!("{}/v1/proxy-providers/{slug}", self.base_url))
            .header("X-Superglue-Key", self.auth_header())
            .send()
            .await
            .map_err(|e| GatewayError::Internal(format!("request failed: {e}")))?;
        let parsed: Deleted = parse_json(resp).await?;
        Ok(parsed.deleted)
    }
}

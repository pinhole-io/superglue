use super::*;

impl RemoteClient {
    pub async fn create_user(
        &self,
        user_id: &str,
        alias: Option<&str>,
        profile_id: Option<&str>,
    ) -> GatewayResult<UserRecord> {
        #[derive(serde::Serialize)]
        struct Body<'a> {
            user_id: &'a str,
            #[serde(skip_serializing_if = "Option::is_none")]
            alias: Option<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            profile_id: Option<&'a str>,
        }
        self.post_json(
            "/v1/users",
            &Body {
                user_id,
                alias,
                profile_id,
            },
        )
        .await
    }

    pub async fn list_users(&self) -> GatewayResult<Vec<UserRecord>> {
        let resp: UsersResponse = self.get_json("/v1/users").await?;
        Ok(resp.users)
    }

    pub async fn update_user(
        &self,
        user_id: &str,
        alias: Option<&str>,
        profile_id: Option<Option<&str>>,
    ) -> GatewayResult<UserRecord> {
        #[derive(serde::Serialize)]
        struct Body<'a> {
            #[serde(skip_serializing_if = "Option::is_none")]
            alias: Option<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            profile_id: Option<Option<&'a str>>,
        }
        self.patch_json(&format!("/v1/users/{user_id}"), &Body { alias, profile_id })
            .await
    }

    pub async fn create_profile(
        &self,
        params: CreateProfileParams<'_>,
    ) -> GatewayResult<ProfileRecord> {
        let CreateProfileParams {
            name,
            description,
            allowed_models,
            routes,
            budget_id,
            max_reasoning_effort,
            enabled,
        } = params;
        #[derive(serde::Serialize)]
        struct Body<'a> {
            name: &'a str,
            #[serde(skip_serializing_if = "Option::is_none")]
            description: Option<&'a str>,
            allowed_models: &'a [String],
            routes: &'a [ProfileRouteStep],
            #[serde(skip_serializing_if = "Option::is_none")]
            budget_id: Option<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            max_reasoning_effort: Option<&'a str>,
            enabled: bool,
        }
        self.post_json(
            "/v1/profiles",
            &Body {
                name,
                description,
                allowed_models,
                routes,
                budget_id,
                max_reasoning_effort,
                enabled,
            },
        )
        .await
    }

    pub async fn list_profiles(&self) -> GatewayResult<Vec<ProfileRecord>> {
        let resp: ProfilesResponse = self.get_json("/v1/profiles").await?;
        Ok(resp.profiles)
    }

    pub async fn update_profile(
        &self,
        params: UpdateProfileParams<'_>,
    ) -> GatewayResult<ProfileRecord> {
        let UpdateProfileParams {
            profile_id,
            name,
            description,
            allowed_models,
            routes,
            budget_id,
            max_reasoning_effort,
            enabled,
        } = params;
        #[derive(serde::Serialize)]
        struct Body<'a> {
            #[serde(skip_serializing_if = "Option::is_none")]
            name: Option<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            description: Option<Option<&'a str>>,
            #[serde(skip_serializing_if = "Option::is_none")]
            allowed_models: Option<&'a [String]>,
            #[serde(skip_serializing_if = "Option::is_none")]
            routes: Option<&'a [ProfileRouteStep]>,
            #[serde(skip_serializing_if = "Option::is_none")]
            budget_id: Option<Option<&'a str>>,
            #[serde(skip_serializing_if = "Option::is_none")]
            max_reasoning_effort: Option<Option<&'a str>>,
            #[serde(skip_serializing_if = "Option::is_none")]
            enabled: Option<bool>,
        }
        self.patch_json(
            &format!("/v1/profiles/{profile_id}"),
            &Body {
                name,
                description,
                allowed_models,
                routes,
                budget_id,
                max_reasoning_effort,
                enabled,
            },
        )
        .await
    }

    pub async fn delete_profile(&self, profile_id: &str) -> GatewayResult<DeleteProfileResult> {
        let resp = self
            .http
            .delete(format!("{}/v1/profiles/{profile_id}", self.base_url))
            .header("X-Superglue-Key", self.auth_header())
            .send()
            .await
            .map_err(|e| GatewayError::Internal(format!("request failed: {e}")))?;
        parse_json(resp).await
    }

    pub async fn delete_user(&self, user_id: &str) -> GatewayResult<DeleteUserResult> {
        let resp = self
            .http
            .delete(format!("{}/v1/users/{user_id}", self.base_url))
            .header("X-Superglue-Key", self.auth_header())
            .send()
            .await
            .map_err(|e| GatewayError::Internal(format!("request failed: {e}")))?;
        parse_json(resp).await
    }

    pub async fn create_key(
        &self,
        user_id: &str,
        models: &[String],
        name: Option<&str>,
        expires_at: Option<&str>,
    ) -> GatewayResult<serde_json::Value> {
        #[derive(serde::Serialize)]
        struct Body<'a> {
            #[serde(skip_serializing_if = "Option::is_none")]
            name: Option<&'a str>,
            user_id: &'a str,
            allowed_models: &'a [String],
            #[serde(skip_serializing_if = "Option::is_none")]
            expires_at: Option<&'a str>,
        }
        self.post_json(
            "/v1/keys",
            &Body {
                name,
                user_id,
                allowed_models: models,
                expires_at,
            },
        )
        .await
    }

    pub async fn list_keys(&self) -> GatewayResult<Vec<ApiKeyListItem>> {
        let resp: KeysResponse = self.get_json("/v1/keys").await?;
        Ok(resp.keys)
    }

    pub async fn update_key(
        &self,
        id: &str,
        active: Option<bool>,
        models: Option<&[String]>,
        expires_at: Option<Option<&str>>,
        metadata: Option<serde_json::Value>,
    ) -> GatewayResult<ApiKeyListItem> {
        #[derive(serde::Serialize)]
        struct Body<'a> {
            #[serde(skip_serializing_if = "Option::is_none")]
            active: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            allowed_models: Option<&'a [String]>,
            #[serde(skip_serializing_if = "Option::is_none")]
            expires_at: Option<Option<&'a str>>,
            #[serde(skip_serializing_if = "Option::is_none")]
            metadata: Option<serde_json::Value>,
        }
        self.patch_json(
            &format!("/v1/keys/{id}"),
            &Body {
                active,
                allowed_models: models,
                expires_at,
                metadata,
            },
        )
        .await
    }

    pub async fn delete_key(&self, id: &str) -> GatewayResult<()> {
        self.delete(&format!("/v1/keys/{id}")).await
    }

    pub async fn create_budget(
        &self,
        max_budget: f64,
        duration_sec: i64,
        enforce: bool,
    ) -> GatewayResult<BudgetRecord> {
        #[derive(serde::Serialize)]
        struct Body {
            max_budget: f64,
            duration_sec: i64,
            enforce: bool,
        }
        self.post_json(
            "/v1/budgets",
            &Body {
                max_budget,
                duration_sec,
                enforce,
            },
        )
        .await
    }

    pub async fn list_budgets(&self) -> GatewayResult<Vec<BudgetRecord>> {
        let resp: BudgetsResponse = self.get_json("/v1/budgets").await?;
        Ok(resp.budgets)
    }

    pub async fn update_budget(
        &self,
        id: &str,
        max_budget: Option<f64>,
        duration_sec: Option<i64>,
        enforce: Option<bool>,
    ) -> GatewayResult<BudgetRecord> {
        #[derive(serde::Serialize)]
        struct Body {
            #[serde(skip_serializing_if = "Option::is_none")]
            max_budget: Option<f64>,
            #[serde(skip_serializing_if = "Option::is_none")]
            duration_sec: Option<i64>,
            #[serde(skip_serializing_if = "Option::is_none")]
            enforce: Option<bool>,
        }
        self.patch_json(
            &format!("/v1/budgets/{id}"),
            &Body {
                max_budget,
                duration_sec,
                enforce,
            },
        )
        .await
    }

    pub async fn delete_budget(&self, id: &str) -> GatewayResult<serde_json::Value> {
        let resp = self
            .http
            .delete(format!("{}/v1/budgets/{id}", self.base_url))
            .header("X-Superglue-Key", self.auth_header())
            .send()
            .await
            .map_err(|e| GatewayError::Internal(format!("request failed: {e}")))?;
        parse_json(resp).await
    }

    pub async fn list_budget_resets(
        &self,
        user_id: Option<&str>,
        limit: u32,
    ) -> GatewayResult<Vec<crate::gateway::db::BudgetResetLogRecord>> {
        let mut req = self
            .http
            .get(format!("{}/v1/budget-resets", self.base_url))
            .header("X-Superglue-Key", self.auth_header())
            .query(&[("limit", limit.to_string())]);
        if let Some(user_id) = user_id {
            req = req.query(&[("user_id", user_id)]);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| GatewayError::Internal(format!("request failed: {e}")))?;
        #[derive(Deserialize)]
        struct ResetsResponse {
            resets: Vec<crate::gateway::db::BudgetResetLogRecord>,
        }
        let parsed: ResetsResponse = parse_json(resp).await?;
        Ok(parsed.resets)
    }

    pub async fn list_models(&self, api_key: &str) -> GatewayResult<Vec<serde_json::Value>> {
        #[derive(Debug, Deserialize)]
        struct ModelsResponse {
            data: Vec<serde_json::Value>,
        }
        let resp = self
            .http
            .get(format!("{}/v1/models", self.base_url))
            .header("X-Superglue-Key", format!("Bearer {api_key}"))
            .send()
            .await
            .map_err(|e| GatewayError::Internal(format!("request failed: {e}")))?;
        let parsed: ModelsResponse = parse_json(resp).await?;
        Ok(parsed.data)
    }
}

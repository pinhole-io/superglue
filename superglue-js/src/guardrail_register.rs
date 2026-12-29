use super::*;

#[napi]
impl Client {
    #[napi]
    pub async fn register_guardrail(
        &self,
        handler: GuardrailCallback,
        stage: Option<String>,
        name: Option<String>,
    ) -> Result<()> {
        let stage_s = stage.as_deref().unwrap_or("both");
        let stages: Vec<GuardrailStage> = match stage_s {
            "input" => vec![GuardrailStage::Input],
            "output" => vec![GuardrailStage::Output],
            "both" => vec![GuardrailStage::Input, GuardrailStage::Output],
            other => {
                return Err(Error::from_reason(format!(
                    "invalid stage {other:?}; expected 'input', 'output', or 'both'"
                )));
            }
        };
        let name_s = name.unwrap_or_else(|| "guardrail".to_string());
        let guardrails = Arc::clone(&self.inner.guardrails);
        let handler = Arc::new(handler);
        for s in &stages {
            let filter = match s {
                GuardrailStage::Input => JsGuardrailStageFilter::Input,
                GuardrailStage::Output => JsGuardrailStageFilter::Output,
            };
            let g = Arc::new(JsGuardrail {
                callback: Arc::clone(&handler),
                stage_filter: filter,
                name: name_s.clone(),
            }) as Arc<dyn GuardrailHandler>;
            let config = GuardrailConfig {
                name: name_s.clone(),
                handler: g,
            };
            match s {
                GuardrailStage::Input => guardrails.add_input(config).await,
                GuardrailStage::Output => guardrails.add_output(config).await,
            }
        }
        Ok(())
    }

    #[napi]
    pub async fn add_blocklist_guardrail(
        &self,
        patterns: Vec<String>,
        action: Option<String>,
        stage: Option<String>,
        name: Option<String>,
    ) -> Result<()> {
        let bl_action = match action.as_deref().unwrap_or("block") {
            "block" => BlocklistAction::Block,
            "redact" => BlocklistAction::Redact,
            other => {
                return Err(Error::from_reason(format!(
                    "invalid action {other:?}; expected 'block' or 'redact'"
                )));
            }
        };
        let patterns_ref: Vec<&str> = patterns.iter().map(|s| s.as_str()).collect();
        let stage_s = stage.as_deref().unwrap_or("both");
        let stages: Vec<GuardrailStage> = match stage_s {
            "input" => vec![GuardrailStage::Input],
            "output" => vec![GuardrailStage::Output],
            "both" => vec![GuardrailStage::Input, GuardrailStage::Output],
            other => {
                return Err(Error::from_reason(format!(
                    "invalid stage {other:?}; expected 'input', 'output', or 'both'"
                )));
            }
        };
        let handler: Arc<dyn GuardrailHandler> = Arc::new(
            BlocklistGuardrail::new(&patterns_ref, bl_action)
                .map_err(|e| Error::from_reason(format!("invalid regex: {e}")))?
                .for_stages(stages.clone()),
        );
        let guardrails = Arc::clone(&self.inner.guardrails);
        let name_str = name.unwrap_or_else(|| "blocklist".to_string());

        if stages.contains(&GuardrailStage::Input) {
            guardrails
                .add_input(GuardrailConfig {
                    name: name_str.clone(),
                    handler: Arc::clone(&handler),
                })
                .await;
        }
        if stages.contains(&GuardrailStage::Output) {
            guardrails
                .add_output(GuardrailConfig {
                    name: name_str,
                    handler,
                })
                .await;
        }
        Ok(())
    }

    #[napi]
    pub async fn add_max_length_guardrail(
        &self,
        max_input: Option<u32>,
        max_output: Option<u32>,
        strategy: Option<String>,
        name: Option<String>,
    ) -> Result<()> {
        let len_strategy = match strategy.as_deref().unwrap_or("block") {
            "block" => LengthStrategy::Block,
            "truncate" => LengthStrategy::Truncate,
            other => {
                return Err(Error::from_reason(format!(
                    "invalid strategy {other:?}; expected 'block' or 'truncate'"
                )));
            }
        };
        let guardrails = Arc::clone(&self.inner.guardrails);
        let handler: Arc<dyn GuardrailHandler> = Arc::new(MaxLengthGuardrail::new(
            max_input.map(|u| u as usize),
            max_output.map(|u| u as usize),
            len_strategy,
        ));
        let name_s = name.unwrap_or_else(|| "max_length".to_string());
        if max_input.is_some() {
            guardrails
                .add_input(GuardrailConfig {
                    name: name_s.clone(),
                    handler: Arc::clone(&handler),
                })
                .await;
        }
        if max_output.is_some() {
            guardrails
                .add_output(GuardrailConfig {
                    name: name_s,
                    handler,
                })
                .await;
        }
        Ok(())
    }

    #[napi]
    pub async fn add_pii_guardrail(
        &self,
        stage: Option<String>,
        name: Option<String>,
    ) -> Result<()> {
        let stage_s = stage.as_deref().unwrap_or("both");
        let stages: Vec<GuardrailStage> = match stage_s {
            "input" => vec![GuardrailStage::Input],
            "output" => vec![GuardrailStage::Output],
            "both" => vec![GuardrailStage::Input, GuardrailStage::Output],
            other => {
                return Err(Error::from_reason(format!(
                    "invalid stage {other:?}; expected 'input', 'output', or 'both'"
                )));
            }
        };
        let guardrails = Arc::clone(&self.inner.guardrails);
        let name_s = name.unwrap_or_else(|| "pii_redact".to_string());
        if stages.contains(&GuardrailStage::Input) {
            guardrails
                .add_input(GuardrailConfig {
                    name: name_s.clone(),
                    handler: Arc::new(
                        PiiRedactGuardrail::new().for_stages(vec![GuardrailStage::Input]),
                    ),
                })
                .await;
        }
        if stages.contains(&GuardrailStage::Output) {
            guardrails
                .add_output(GuardrailConfig {
                    name: name_s,
                    handler: Arc::new(
                        PiiRedactGuardrail::new().for_stages(vec![GuardrailStage::Output]),
                    ),
                })
                .await;
        }
        Ok(())
    }

    #[napi]
    pub async fn add_typesafe_guardrail(
        &self,
        #[napi(ts_arg_type = "Record<string, unknown>")] policy: Value,
        stage: Option<String>,
        name: Option<String>,
    ) -> Result<()> {
        let stage_s = stage.as_deref().unwrap_or("both");
        let stages: Vec<GuardrailStage> = match stage_s {
            "input" => vec![GuardrailStage::Input],
            "output" => vec![GuardrailStage::Output],
            "both" => vec![GuardrailStage::Input, GuardrailStage::Output],
            other => {
                return Err(Error::from_reason(format!(
                    "invalid stage {other:?}; expected 'input', 'output', or 'both'"
                )));
            }
        };
        let policy: superglue::systemone::TypeSafeGuardrailPolicy =
            serde_json::from_value(policy).map_err(|e| Error::from_reason(e.to_string()))?;
        let creds = superglue::chat::credentials_for(&self.inner.options);
        let handler: Arc<dyn GuardrailHandler> =
            Arc::new(superglue::systemone::TypeSafeGuardrail::new(
                Arc::clone(&self.inner.http),
                creds,
                policy,
            ));
        let guardrails = Arc::clone(&self.inner.guardrails);
        let name_s = name.unwrap_or_else(|| "typesafe".to_string());
        if stages.contains(&GuardrailStage::Input) {
            guardrails
                .add_input(GuardrailConfig {
                    name: name_s.clone(),
                    handler: Arc::clone(&handler),
                })
                .await;
        }
        if stages.contains(&GuardrailStage::Output) {
            guardrails
                .add_output(GuardrailConfig {
                    name: name_s,
                    handler,
                })
                .await;
        }
        Ok(())
    }

    #[napi]
    pub async fn run_agent(
        &self,
        spec: &AgentSpecJs,
        user_message: String,
        timeout_secs: Option<i64>,
        connect_timeout_secs: Option<i64>,
        request_id: Option<String>,
    ) -> Result<CompletionOutcomeJs> {
        let http = effective_http(&self.inner.http, timeout_secs, connect_timeout_secs)?;
        let registry = Arc::clone(&self.inner.registry);
        let hooks = Arc::clone(&self.inner.hooks);
        let guardrails = Arc::clone(&self.inner.guardrails);

        let engine = SgAgentEngine::new(spec.inner.clone())
            .with_hooks(Arc::clone(&hooks))
            .with_guardrails(Arc::clone(&guardrails));

        let mut opts = self.inner.options.clone();
        if !spec.inner.model.is_empty() {
            opts.model = spec.inner.model.clone();
        }
        opts.max_tool_rounds = spec.inner.max_tool_rounds;
        opts.request_id = request_id;
        if let Some(re) = &spec.inner.reasoning_effort {
            opts.reasoning_effort = Some(re.clone());
        }

        let outcome = engine
            .run(&http, &registry, user_message, &opts)
            .await
            .map_err(|e| Error::from_reason(e.to_string()))?;
        completion_outcome_to_js(outcome)
    }
}

#[napi]
impl JsAgentEngine {
    #[napi]
    pub async fn register_guardrail(
        &self,
        handler: GuardrailCallback,
        stage: Option<String>,
        name: Option<String>,
    ) -> Result<()> {
        let stage_s = stage.as_deref().unwrap_or("both");
        let stages: Vec<GuardrailStage> = match stage_s {
            "input" => vec![GuardrailStage::Input],
            "output" => vec![GuardrailStage::Output],
            "both" => vec![GuardrailStage::Input, GuardrailStage::Output],
            other => {
                return Err(Error::from_reason(format!("invalid stage {other:?}")));
            }
        };
        let name_s = name.unwrap_or_else(|| "guardrail".to_string());
        let handler = Arc::new(handler);
        for s in &stages {
            let filter = match s {
                GuardrailStage::Input => JsGuardrailStageFilter::Input,
                GuardrailStage::Output => JsGuardrailStageFilter::Output,
            };
            let g = Arc::new(JsGuardrail {
                callback: Arc::clone(&handler),
                stage_filter: filter,
                name: name_s.clone(),
            }) as Arc<dyn GuardrailHandler>;
            let config = GuardrailConfig {
                name: name_s.clone(),
                handler: g,
            };
            match s {
                GuardrailStage::Input => self.guardrails.add_input(config).await,
                GuardrailStage::Output => self.guardrails.add_output(config).await,
            }
        }
        Ok(())
    }
}

use super::*;

impl PyClient {
    pub(super) fn register_guardrail_impl(
        &self,
        py: Python<'_>,
        handler: Py<PyAny>,
        stage: &str,
        name: &str,
    ) -> PyResult<()> {
        let stages: Vec<GuardrailStage> = match stage {
            "input" => vec![GuardrailStage::Input],
            "output" => vec![GuardrailStage::Output],
            "both" => vec![GuardrailStage::Input, GuardrailStage::Output],
            other => {
                return Err(PyValueError::new_err(format!(
                    "invalid stage {other:?}; expected 'input', 'output', or 'both'"
                )));
            }
        };
        let cb = Arc::new(handler.clone_ref(py));
        let guardrails = Arc::clone(&self.guardrails);
        let name_s = name.to_string();
        py.detach(move || {
            runtime().block_on(async {
                for s in &stages {
                    let filter = if stages.len() == 2 {
                        PyGuardrailStageFilter::Both
                    } else {
                        match s {
                            GuardrailStage::Input => PyGuardrailStageFilter::Input,
                            GuardrailStage::Output => PyGuardrailStageFilter::Output,
                        }
                    };
                    let g = Arc::new(PythonGuardrail {
                        callback: Arc::clone(&cb),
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
            });
        });
        Ok(())
    }

    pub(super) fn add_blocklist_guardrail_impl(
        &self,
        py: Python<'_>,
        patterns: Vec<String>,
        action: &str,
        stage: &str,
        name: &str,
    ) -> PyResult<()> {
        let bl_action = match action {
            "block" => BlocklistAction::Block,
            "redact" => BlocklistAction::Redact,
            other => {
                return Err(PyValueError::new_err(format!(
                    "invalid action {other:?}; expected 'block' or 'redact'"
                )));
            }
        };
        let stages = match stage {
            "input" => vec![GuardrailStage::Input],
            "output" => vec![GuardrailStage::Output],
            "both" => vec![GuardrailStage::Input, GuardrailStage::Output],
            other => {
                return Err(PyValueError::new_err(format!(
                    "invalid stage {other:?}; expected 'input', 'output', or 'both'"
                )));
            }
        };
        let patterns_ref: Vec<&str> = patterns.iter().map(|s| s.as_str()).collect();
        let handler = BlocklistGuardrail::new(&patterns_ref, bl_action)
            .map_err(|e| PyValueError::new_err(format!("invalid regex: {e}")))?
            .for_stages(stages.clone());
        let shared_handler: Arc<dyn GuardrailHandler> = Arc::new(handler);

        let guardrails = Arc::clone(&self.guardrails);
        let name_s = name.to_string();
        py.detach(move || {
            runtime().block_on(async {
                if stages.contains(&GuardrailStage::Input) {
                    guardrails
                        .add_input(GuardrailConfig {
                            name: name_s.clone(),
                            handler: Arc::clone(&shared_handler),
                        })
                        .await;
                }
                if stages.contains(&GuardrailStage::Output) {
                    guardrails
                        .add_output(GuardrailConfig {
                            name: name_s,
                            handler: shared_handler,
                        })
                        .await;
                }
            });
        });
        Ok(())
    }

    pub(super) fn add_max_length_guardrail_impl(
        &self,
        py: Python<'_>,
        max_input: Option<usize>,
        max_output: Option<usize>,
        strategy: &str,
        name: &str,
    ) -> PyResult<()> {
        let len_strategy = match strategy {
            "block" => LengthStrategy::Block,
            "truncate" => LengthStrategy::Truncate,
            other => {
                return Err(PyValueError::new_err(format!(
                    "invalid strategy {other:?}; expected 'block' or 'truncate'"
                )));
            }
        };
        let guardrails = Arc::clone(&self.guardrails);
        let handler: Arc<dyn GuardrailHandler> =
            Arc::new(MaxLengthGuardrail::new(max_input, max_output, len_strategy));
        let name_s = name.to_string();
        py.detach(move || {
            runtime().block_on(async {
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
                            handler: Arc::clone(&handler),
                        })
                        .await;
                }
            });
        });
        Ok(())
    }

    pub(super) fn add_pii_guardrail_impl(
        &self,
        py: Python<'_>,
        stage: &str,
        name: &str,
    ) -> PyResult<()> {
        let stages: Vec<GuardrailStage> = match stage {
            "input" => vec![GuardrailStage::Input],
            "output" => vec![GuardrailStage::Output],
            "both" => vec![GuardrailStage::Input, GuardrailStage::Output],
            other => {
                return Err(PyValueError::new_err(format!(
                    "invalid stage {other:?}; expected 'input', 'output', or 'both'"
                )));
            }
        };
        let guardrails = Arc::clone(&self.guardrails);
        let name_s = name.to_string();
        let shared_handler: Arc<dyn GuardrailHandler> =
            Arc::new(PiiRedactGuardrail::new().for_stages(stages.clone()));
        py.detach(move || {
            runtime().block_on(async {
                if stages.contains(&GuardrailStage::Input) {
                    guardrails
                        .add_input(GuardrailConfig {
                            name: name_s.clone(),
                            handler: Arc::clone(&shared_handler),
                        })
                        .await;
                }
                if stages.contains(&GuardrailStage::Output) {
                    guardrails
                        .add_output(GuardrailConfig {
                            name: name_s,
                            handler: shared_handler,
                        })
                        .await;
                }
            });
        });
        Ok(())
    }

    pub(super) fn add_typesafe_guardrail_impl(
        &self,
        py: Python<'_>,
        policy: Bound<'_, PyAny>,
        stage: &str,
        name: &str,
    ) -> PyResult<()> {
        let stages: Vec<GuardrailStage> = match stage {
            "input" => vec![GuardrailStage::Input],
            "output" => vec![GuardrailStage::Output],
            "both" => vec![GuardrailStage::Input, GuardrailStage::Output],
            other => {
                return Err(PyValueError::new_err(format!(
                    "invalid stage {other:?}; expected 'input', 'output', or 'both'"
                )));
            }
        };
        let policy_value = json_bridge::py_to_json(policy)?;
        let policy: superglue::systemone::TypeSafeGuardrailPolicy =
            serde_json::from_value(policy_value)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let creds = superglue::chat::credentials_for(&self.options);
        let handler: Arc<dyn GuardrailHandler> = Arc::new(
            superglue::systemone::TypeSafeGuardrail::new(Arc::clone(&self.http), creds, policy),
        );
        let guardrails = Arc::clone(&self.guardrails);
        let name_s = name.to_string();
        py.detach(move || {
            runtime().block_on(async {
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
            });
        });
        Ok(())
    }
}

use super::*;

impl JudgeBuilder {
    /// Start a judge. The model and timeout use the System One defaults.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            config: JudgeConfig {
                id: id.into(),
                model: default_model(),
                timeout_ms: default_timeout_ms(),
                state_chars: None,
                on_error: OnError::Error,
                questions: BTreeMap::new(),
                outputs: Vec::new(),
                repeat: None,
            },
        }
    }

    #[must_use]
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.config.model = model.into();
        self
    }

    #[must_use]
    pub fn timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.config.timeout_ms = timeout_ms;
        self
    }

    /// Clip text state to `chars`. `0` uses the default snippet length.
    #[must_use]
    pub fn state_chars(mut self, chars: usize) -> Self {
        self.config.state_chars = Some(chars);
        self
    }

    #[must_use]
    pub fn on_error(mut self, on_error: OnError) -> Self {
        self.config.on_error = on_error;
        self
    }

    #[must_use]
    pub fn noul(self, id: impl Into<String>, instructions: impl Into<String>) -> NoulStep {
        NoulStep {
            parent: self,
            id: id.into(),
            instructions: instructions.into(),
            yes: None,
            no: None,
        }
    }

    #[must_use]
    pub fn choice(self, id: impl Into<String>, instructions: impl Into<String>) -> ChoiceStep {
        ChoiceStep {
            parent: self,
            id: id.into(),
            instructions: instructions.into(),
            options: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn score(self, id: impl Into<String>, instructions: impl Into<String>) -> ScoreStep {
        ScoreStep {
            parent: self,
            id: id.into(),
            instructions: instructions.into(),
            levels: Vec::new(),
        }
    }

    #[must_use]
    pub fn noul_output(self, name: impl Into<String>, from: impl Into<String>) -> NoulOutputStep {
        NoulOutputStep {
            parent: self,
            name: name.into(),
            from: from.into(),
            threshold: None,
            required: false,
        }
    }

    #[must_use]
    pub fn choice_output(
        self,
        name: impl Into<String>,
        from: impl Into<String>,
    ) -> ChoiceOutputStep {
        ChoiceOutputStep {
            parent: self,
            name: name.into(),
            from: from.into(),
            min_confidence: 0.0,
            map: BTreeMap::new(),
            omit: Vec::new(),
            on_unknown: UnknownPolicy::Error,
            required: false,
            emit_confidence: false,
        }
    }

    #[must_use]
    pub fn score_output(self, name: impl Into<String>, from: impl Into<String>) -> ScoreOutputStep {
        ScoreOutputStep {
            parent: self,
            name: name.into(),
            from: from.into(),
            min: None,
            required: false,
        }
    }

    /// One Noul question, stamped once per item.
    #[must_use]
    pub fn repeat_noul(
        self,
        name: impl Into<String>,
        instructions: impl Into<String>,
    ) -> RepeatNoulStep {
        RepeatNoulStep {
            parent: self,
            name: name.into(),
            instructions: instructions.into(),
            yes: None,
            no: None,
            id_prefix: String::new(),
            threshold: None,
        }
    }

    /// One choice question, stamped once per item.
    #[must_use]
    pub fn repeat_choice(
        self,
        name: impl Into<String>,
        instructions: impl Into<String>,
    ) -> RepeatChoiceStep {
        RepeatChoiceStep {
            parent: self,
            name: name.into(),
            instructions: instructions.into(),
            options: BTreeMap::new(),
            id_prefix: String::new(),
            min_confidence: 0.0,
            map: BTreeMap::new(),
            omit: Vec::new(),
            on_unknown: UnknownPolicy::Error,
        }
    }

    /// One score question, stamped once per item.
    #[must_use]
    pub fn repeat_score(
        self,
        name: impl Into<String>,
        instructions: impl Into<String>,
    ) -> RepeatScoreStep {
        RepeatScoreStep {
            parent: self,
            name: name.into(),
            instructions: instructions.into(),
            levels: Vec::new(),
            id_prefix: String::new(),
            min: None,
        }
    }

    /// Validate the config and return it.
    pub fn build(self) -> Result<JudgeConfig, JudgeError> {
        self.config.validate()?;
        Ok(self.config)
    }
}

impl RepeatChoiceStep {
    #[must_use]
    pub fn option(mut self, key: impl Into<String>, description: impl Into<String>) -> Self {
        self.options.insert(key.into(), description.into());
        self
    }

    #[must_use]
    pub fn id_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.id_prefix = prefix.into();
        self
    }

    #[must_use]
    pub fn min_confidence(mut self, min_confidence: f64) -> Self {
        self.min_confidence = min_confidence;
        self
    }

    #[must_use]
    pub fn map_bool(mut self, key: impl Into<String>, value: bool) -> Self {
        self.map.insert(key.into(), MappedValue::Bool(value));
        self
    }

    #[must_use]
    pub fn omit(mut self, value: impl Into<String>) -> Self {
        self.omit.push(value.into());
        self
    }

    #[must_use]
    pub fn on_unknown(mut self, policy: UnknownPolicy) -> Self {
        self.on_unknown = policy;
        self
    }

    #[must_use]
    pub fn done(mut self) -> JudgeBuilder {
        self.parent.config.repeat = Some(RepeatSpec {
            id_prefix: self.id_prefix,
            template: QuestionSpec::Choice {
                instructions: self.instructions,
                options: self.options,
            },
            output: RepeatOutput::Choice {
                name: self.name,
                min_confidence: self.min_confidence,
                map: self.map,
                omit: self.omit,
                on_unknown: self.on_unknown,
            },
        });
        self.parent
    }
}

/// A repeated score. Item levels replace the template levels.
#[derive(Debug)]
pub struct RepeatScoreStep {
    pub(super) parent: JudgeBuilder,
    pub(super) name: String,
    pub(super) instructions: String,
    pub(super) levels: Vec<String>,
    pub(super) id_prefix: String,
    pub(super) min: Option<f64>,
}

impl RepeatScoreStep {
    #[must_use]
    pub fn level(mut self, level: impl Into<String>) -> Self {
        self.levels.push(level.into());
        self
    }

    #[must_use]
    pub fn id_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.id_prefix = prefix.into();
        self
    }

    #[must_use]
    pub fn min(mut self, min: f64) -> Self {
        self.min = Some(min);
        self
    }

    #[must_use]
    pub fn done(mut self) -> JudgeBuilder {
        self.parent.config.repeat = Some(RepeatSpec {
            id_prefix: self.id_prefix,
            template: QuestionSpec::Score {
                instructions: self.instructions,
                levels: self.levels,
            },
            output: RepeatOutput::Score {
                name: self.name,
                min: self.min,
            },
        });
        self.parent
    }
}

pub(super) fn noul_criteria(yes: Option<String>, no: Option<String>) -> Option<NoulCriteria> {
    if yes.is_none() && no.is_none() {
        None
    } else {
        Some(NoulCriteria { yes, no })
    }
}

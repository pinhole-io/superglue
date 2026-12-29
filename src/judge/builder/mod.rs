//! Rust builder for a [`JudgeConfig`](super::JudgeConfig).
//!
//! `build` calls `validate`. JSON loading stays on `from_json`.

use std::collections::BTreeMap;

use crate::systemone::NoulCriteria;

use super::JudgeError;
use super::config::{
    JudgeConfig, MappedValue, OnError, OutputSpec, QuestionSpec, RepeatOutput, RepeatSpec,
    UnknownPolicy, default_model, default_timeout_ms,
};

mod repeat;

use repeat::noul_criteria;

/// Builds one judge in code. Nested steps return here from `done`.
#[derive(Debug)]
pub struct JudgeBuilder {
    config: JudgeConfig,
}

/// A fixed Noul question. [`done`](Self::done) returns the parent builder.
#[derive(Debug)]
pub struct NoulStep {
    parent: JudgeBuilder,
    id: String,
    instructions: String,
    yes: Option<String>,
    no: Option<String>,
}

impl NoulStep {
    #[must_use]
    pub fn criteria(mut self, yes: impl Into<String>, no: impl Into<String>) -> Self {
        self.yes = Some(yes.into());
        self.no = Some(no.into());
        self
    }

    #[must_use]
    pub fn done(mut self) -> JudgeBuilder {
        self.parent.config.questions.insert(
            self.id,
            QuestionSpec::Noul {
                instructions: self.instructions,
                criteria: noul_criteria(self.yes, self.no),
            },
        );
        self.parent
    }
}

/// A fixed choice question. [`done`](Self::done) returns the parent builder.
#[derive(Debug)]
pub struct ChoiceStep {
    parent: JudgeBuilder,
    id: String,
    instructions: String,
    options: BTreeMap<String, String>,
}

impl ChoiceStep {
    #[must_use]
    pub fn option(mut self, key: impl Into<String>, description: impl Into<String>) -> Self {
        self.options.insert(key.into(), description.into());
        self
    }

    #[must_use]
    pub fn done(mut self) -> JudgeBuilder {
        self.parent.config.questions.insert(
            self.id,
            QuestionSpec::Choice {
                instructions: self.instructions,
                options: self.options,
            },
        );
        self.parent
    }
}

/// A fixed score question. [`done`](Self::done) returns the parent builder.
#[derive(Debug)]
pub struct ScoreStep {
    parent: JudgeBuilder,
    id: String,
    instructions: String,
    levels: Vec<String>,
}

impl ScoreStep {
    #[must_use]
    pub fn level(mut self, level: impl Into<String>) -> Self {
        self.levels.push(level.into());
        self
    }

    #[must_use]
    pub fn done(mut self) -> JudgeBuilder {
        self.parent.config.questions.insert(
            self.id,
            QuestionSpec::Score {
                instructions: self.instructions,
                levels: self.levels,
            },
        );
        self.parent
    }
}

/// A Noul output. A threshold makes the verdict a bool.
#[derive(Debug)]
pub struct NoulOutputStep {
    parent: JudgeBuilder,
    name: String,
    from: String,
    threshold: Option<f64>,
    required: bool,
}

impl NoulOutputStep {
    /// `noul >= threshold` becomes `true`.
    #[must_use]
    pub fn threshold(mut self, threshold: f64) -> Self {
        self.threshold = Some(threshold);
        self
    }

    #[must_use]
    pub fn required(mut self) -> Self {
        self.required = true;
        self
    }

    #[must_use]
    pub fn done(mut self) -> JudgeBuilder {
        self.parent.config.outputs.push(OutputSpec::Noul {
            name: self.name,
            from: self.from,
            threshold: self.threshold,
            required: self.required,
        });
        self.parent
    }
}

/// A choice output. [`done`](Self::done) returns the parent builder.
#[derive(Debug)]
pub struct ChoiceOutputStep {
    parent: JudgeBuilder,
    name: String,
    from: String,
    min_confidence: f64,
    map: BTreeMap<String, MappedValue>,
    omit: Vec<String>,
    on_unknown: UnknownPolicy,
    required: bool,
    emit_confidence: bool,
}

impl ChoiceOutputStep {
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
    pub fn map_text(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.map.insert(key.into(), MappedValue::Text(value.into()));
        self
    }

    #[must_use]
    pub fn map_number(mut self, key: impl Into<String>, value: f64) -> Self {
        self.map.insert(key.into(), MappedValue::Number(value));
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
    pub fn required(mut self) -> Self {
        self.required = true;
        self
    }

    /// Also store `{name}_confidence` as a number.
    #[must_use]
    pub fn emit_confidence(mut self) -> Self {
        self.emit_confidence = true;
        self
    }

    #[must_use]
    pub fn done(mut self) -> JudgeBuilder {
        self.parent.config.outputs.push(OutputSpec::Choice {
            name: self.name,
            from: self.from,
            min_confidence: self.min_confidence,
            map: self.map,
            omit: self.omit,
            on_unknown: self.on_unknown,
            required: self.required,
            emit_confidence: self.emit_confidence,
        });
        self.parent
    }
}

/// A score output. Scores below `min` are omitted.
#[derive(Debug)]
pub struct ScoreOutputStep {
    parent: JudgeBuilder,
    name: String,
    from: String,
    min: Option<f64>,
    required: bool,
}

impl ScoreOutputStep {
    #[must_use]
    pub fn min(mut self, min: f64) -> Self {
        self.min = Some(min);
        self
    }

    #[must_use]
    pub fn required(mut self) -> Self {
        self.required = true;
        self
    }

    #[must_use]
    pub fn done(mut self) -> JudgeBuilder {
        self.parent.config.outputs.push(OutputSpec::Score {
            name: self.name,
            from: self.from,
            min: self.min,
            required: self.required,
        });
        self.parent
    }
}

/// A repeated Noul. The verdict map is keyed by item id.
#[derive(Debug)]
pub struct RepeatNoulStep {
    parent: JudgeBuilder,
    name: String,
    instructions: String,
    yes: Option<String>,
    no: Option<String>,
    id_prefix: String,
    threshold: Option<f64>,
}

impl RepeatNoulStep {
    #[must_use]
    pub fn criteria(mut self, yes: impl Into<String>, no: impl Into<String>) -> Self {
        self.yes = Some(yes.into());
        self.no = Some(no.into());
        self
    }

    /// Prefix on the wire question id. The verdict key stays the item id.
    #[must_use]
    pub fn id_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.id_prefix = prefix.into();
        self
    }

    /// `noul >= threshold` becomes `true`.
    #[must_use]
    pub fn threshold(mut self, threshold: f64) -> Self {
        self.threshold = Some(threshold);
        self
    }

    #[must_use]
    pub fn done(mut self) -> JudgeBuilder {
        self.parent.config.repeat = Some(RepeatSpec {
            id_prefix: self.id_prefix,
            template: QuestionSpec::Noul {
                instructions: self.instructions,
                criteria: noul_criteria(self.yes, self.no),
            },
            output: RepeatOutput::Noul {
                name: self.name,
                threshold: self.threshold,
            },
        });
        self.parent
    }
}

/// A repeated choice. Item options replace the template options.
#[derive(Debug)]
pub struct RepeatChoiceStep {
    parent: JudgeBuilder,
    name: String,
    instructions: String,
    options: BTreeMap<String, String>,
    id_prefix: String,
    min_confidence: f64,
    map: BTreeMap<String, MappedValue>,
    omit: Vec<String>,
    on_unknown: UnknownPolicy,
}

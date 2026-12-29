use super::*;

pub(super) fn map_output(
    name: &str,
    output: &OutputSpec,
    answer: Option<&Answer>,
    options: &BTreeMap<String, String>,
) -> Result<Option<VerdictValue>, JudgeError> {
    match output {
        OutputSpec::Noul { threshold, .. } => map_noul(answer, *threshold),
        OutputSpec::Choice {
            min_confidence,
            map,
            omit,
            on_unknown,
            ..
        } => map_choice(
            name,
            answer,
            *min_confidence,
            map,
            omit,
            *on_unknown,
            options,
        ),
        OutputSpec::Score { min, .. } => map_score(answer, *min),
    }
}

pub(super) fn map_repeat(
    name: &str,
    output: &RepeatOutput,
    answer: Option<&Answer>,
    options: &BTreeMap<String, String>,
) -> Result<Option<VerdictValue>, JudgeError> {
    match output {
        RepeatOutput::Noul { threshold, .. } => map_noul(answer, *threshold),
        RepeatOutput::Choice {
            min_confidence,
            map,
            omit,
            on_unknown,
            ..
        } => map_choice(
            name,
            answer,
            *min_confidence,
            map,
            omit,
            *on_unknown,
            options,
        ),
        RepeatOutput::Score { min, .. } => map_score(answer, *min),
    }
}

pub(super) fn map_noul(
    answer: Option<&Answer>,
    threshold: Option<f64>,
) -> Result<Option<VerdictValue>, JudgeError> {
    let Some(noul) = answer.and_then(Answer::noul) else {
        return Ok(None);
    };
    Ok(Some(match threshold {
        Some(threshold) => VerdictValue::Bool(noul >= threshold),
        None => VerdictValue::Number(noul),
    }))
}

pub(super) fn map_score(
    answer: Option<&Answer>,
    min: Option<f64>,
) -> Result<Option<VerdictValue>, JudgeError> {
    let Some(score) = answer.and_then(Answer::score) else {
        return Ok(None);
    };
    if min.is_some_and(|min| score < min) {
        return Ok(None);
    }
    Ok(Some(VerdictValue::Number(score)))
}

pub(super) fn map_choice(
    name: &str,
    answer: Option<&Answer>,
    min_confidence: f64,
    map: &BTreeMap<String, MappedValue>,
    omit: &[String],
    on_unknown: UnknownPolicy,
    options: &BTreeMap<String, String>,
) -> Result<Option<VerdictValue>, JudgeError> {
    let Some(Answer::Choice {
        choice, confidence, ..
    }) = answer
    else {
        return Ok(None);
    };
    if *confidence < min_confidence {
        return Ok(None);
    }
    if omit.iter().any(|item| item == choice) {
        return Ok(None);
    }
    if !map.is_empty() {
        return match map.get(choice) {
            Some(value) => Ok(Some(mapped_to_value(value))),
            None => unknown(name, choice, on_unknown),
        };
    }
    if !options.is_empty() && !options.contains_key(choice) {
        return unknown(name, choice, on_unknown);
    }
    Ok(Some(VerdictValue::Text(choice.clone())))
}

pub(super) fn record_choice_confidence(
    values: &mut BTreeMap<String, VerdictValue>,
    output: &OutputSpec,
    response: &SystemOneResponse,
) {
    let OutputSpec::Choice {
        emit_confidence: true,
        name,
        from,
        ..
    } = output
    else {
        return;
    };
    let key = format!("{name}_confidence");
    if values.contains_key(&key) {
        return;
    }
    let Some(confidence) = response.answer(from).and_then(Answer::confidence) else {
        return;
    };
    values.insert(key, VerdictValue::Number(confidence));
}

pub(super) fn unknown(
    name: &str,
    choice: &str,
    policy: UnknownPolicy,
) -> Result<Option<VerdictValue>, JudgeError> {
    match policy {
        UnknownPolicy::Error => Err(JudgeError::Unknown(name.to_string())),
        UnknownPolicy::Omit => Ok(None),
        UnknownPolicy::Pass => Ok(Some(VerdictValue::Text(choice.to_string()))),
    }
}

pub(super) fn mapped_to_value(value: &MappedValue) -> VerdictValue {
    match value {
        MappedValue::Bool(value) => VerdictValue::Bool(*value),
        MappedValue::Number(value) => VerdictValue::Number(*value),
        MappedValue::Text(value) => VerdictValue::Text(value.clone()),
    }
}

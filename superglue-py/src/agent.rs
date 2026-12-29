use super::*;

#[pymethods]
impl PyAgentSpec {
    #[new]
    #[pyo3(signature = (name, persona, **kwargs))]
    fn new(name: String, persona: String, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        reject_unknown_kwargs(kwargs, AGENT_SPEC_KWARGS)?;
        let goals: Option<Vec<String>> = kwargs_get(kwargs, "goals")?;
        let constraints: Option<Vec<String>> = kwargs_get(kwargs, "constraints")?;
        let model: String = kwargs_or(kwargs, "model", String::new())?;
        let max_tool_rounds: u32 = kwargs_or(kwargs, "max_tool_rounds", 16)?;
        let max_output_retries: u32 = kwargs_or(kwargs, "max_output_retries", 3)?;
        let system_prompt: Option<String> = kwargs_get(kwargs, "system_prompt")?;
        let reasoning_effort: Option<String> = kwargs_get(kwargs, "reasoning_effort")?;
        let mut spec = AgentSpec::new(name, persona)
            .with_model(model)
            .with_max_tool_rounds(max_tool_rounds);
        spec.max_output_retries = max_output_retries;
        spec.reasoning_effort = reasoning_effort;
        if let Some(g) = goals {
            spec.goals = g;
        }
        if let Some(c) = constraints {
            spec.constraints = c;
        }
        if let Some(sp) = system_prompt {
            spec = spec.with_system_prompt(sp);
        }
        Ok(PyAgentSpec { inner: spec })
    }

    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }
    #[getter]
    fn persona(&self) -> &str {
        &self.inner.persona
    }
    #[getter]
    fn goals(&self) -> Vec<String> {
        self.inner.goals.clone()
    }
    #[getter]
    fn constraints(&self) -> Vec<String> {
        self.inner.constraints.clone()
    }
    #[getter]
    fn model(&self) -> &str {
        &self.inner.model
    }
    #[getter]
    fn max_tool_rounds(&self) -> u32 {
        self.inner.max_tool_rounds
    }
    #[getter]
    fn max_output_retries(&self) -> u32 {
        self.inner.max_output_retries
    }
    #[getter]
    fn reasoning_effort(&self) -> Option<String> {
        self.inner.reasoning_effort.clone()
    }

    fn compile_system_prompt(&self) -> String {
        self.inner.compile_system_prompt()
    }

    fn __repr__(&self) -> String {
        format!(
            "AgentSpec(name={:?}, persona={:?}, goals={:?}, constraints={:?})",
            self.inner.name, self.inner.persona, self.inner.goals, self.inner.constraints
        )
    }
}

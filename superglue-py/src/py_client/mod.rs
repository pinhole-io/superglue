use super::*;

mod completion;
mod guardrails;
mod setup;
mod tasks;

/// Build the single `#[pymethods]` block for `PyClient`.
///
/// PyO3 allows one `#[pymethods]` block per class. Each entry keeps the
/// original signature and forwards to the implementation in a child module.
/// Signatures pass through as raw tokens so PyO3 can inspect their types.
macro_rules! client_methods {
    ($($(#[$meta:meta])* [$($sig:tt)*] => { $body:expr })*) => {
        #[pymethods]
        impl PyClient {
            $(
                $(#[$meta])*
                $($sig)* {
                    $body
                }
            )*
        }
    };
}

client_methods! {
    #[new]
    #[pyo3(signature = (api_key, **kwargs))]
    [fn new(api_key: String, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self>] => { Self::new_impl(api_key, kwargs) }

    /// Upload a file to the provider Files API (OpenAI/xAI) or return inline metadata (Anthropic).
    #[pyo3(signature = (path, purpose = "user_data", provider = None))]
    [fn upload_file(
        &self,
        py: Python<'_>,
        path: String,
        purpose: &str,
        provider: Option<String>,
    ) -> PyResult<PyUploadedFile>] => { self.upload_file_impl(py, path, purpose, provider) }

    /// Build a user message with inline file bytes (base64-encoded for the API).
    #[staticmethod]
    #[pyo3(signature = (filename, file_bytes, text=None))]
    [fn message_with_file_bytes(
        py: Python<'_>,
        filename: String,
        file_bytes: &[u8],
        text: Option<String>,
    ) -> PyResult<Py<PyAny>>] => { Self::message_with_file_bytes_impl(py, filename, file_bytes, text) }

    /// Register a tool callable.
    ///
    /// Args:
    ///   name (str): Tool name (must be unique).
    ///   description (str): Human-readable description shown to the model.
    ///   parameters (dict): JSON Schema dict describing the tool's parameters.
    ///   fn (callable): Python function `def fn(args: dict) -> dict`.
    #[pyo3(signature = (name, description, parameters, r#fn, static_tool = false))]
    [fn register_tool(
        &self,
        py: Python<'_>,
        name: String,
        description: String,
        parameters: Bound<'_, PyAny>,
        r#fn: Py<PyAny>,
        static_tool: bool,
    ) -> PyResult<()>] => { self.register_tool_impl(py, name, description, parameters, r#fn, static_tool) }

    /// Register a lifecycle hook.
    ///
    /// Args:
    ///   stage (str): One of "pre_completion", "post_completion", "pre_tool", "post_tool",
    ///                "on_retry", "pre_batch_item", "post_batch_item".
    ///   handler (callable): ``fn(ctx: dict) -> str | dict | None``
    ///     Receives ``{"stage": str, "content": str, "metadata": dict}``.
    ///     Return ``None`` to keep content unchanged, a ``str`` to replace content,
    ///     or a dict with a ``"content"`` key.
    ///   name (str): Human-readable name for logging (default "hook").
    ///   error_strategy (str): "skip" (default) or "abort".
    #[pyo3(signature = (stage, handler, name="hook", error_strategy="skip"))]
    [fn register_hook(
        &self,
        py: Python<'_>,
        stage: &str,
        handler: Py<PyAny>,
        name: &str,
        error_strategy: &str,
    ) -> PyResult<()>] => { self.register_hook_impl(py, stage, handler, name, error_strategy) }

    /// Opaque pointer to the internal tool registry (for extension modules).
    [fn tools_registry_ptr(&self) -> u64] => { self.tools_registry_ptr_impl() }

    /// Opaque pointer to the internal hook registry (for extension modules).
    [fn hooks_registry_ptr(&self) -> u64] => { self.hooks_registry_ptr_impl() }

    // ------------------------------------------------------------------
    // Guardrail registration
    // ------------------------------------------------------------------

    /// Register a custom Python guardrail callable.
    ///
    /// Args:
    ///   handler (callable): ``fn(content: str) -> str | None``
    ///     - Return ``None`` or the original string → allow unchanged.
    ///     - Return a new string → allow with transformation (e.g. redaction).
    ///     - Raise any exception → block (the exception message is the reason).
    ///   stage (str): ``"input"``, ``"output"``, or ``"both"`` (default).
    ///   name (str): Human-readable name used in error messages (default "guardrail").
    #[pyo3(signature = (handler, stage="both", name="guardrail"))]
    [fn register_guardrail(
        &self,
        py: Python<'_>,
        handler: Py<PyAny>,
        stage: &str,
        name: &str,
    ) -> PyResult<()>] => { self.register_guardrail_impl(py, handler, stage, name) }

    /// Register a built-in blocklist guardrail.
    ///
    /// Args:
    ///   patterns (list[str]): List of regex patterns to match.
    ///   action (str): ``"block"`` (default) or ``"redact"``.
    ///   stage (str): ``"input"``, ``"output"``, or ``"both"`` (default).
    ///   name (str): Human-readable name (default "blocklist").
    #[pyo3(signature = (patterns, action="block", stage="both", name="blocklist"))]
    [fn add_blocklist_guardrail(
        &self,
        py: Python<'_>,
        patterns: Vec<String>,
        action: &str,
        stage: &str,
        name: &str,
    ) -> PyResult<()>] => { self.add_blocklist_guardrail_impl(py, patterns, action, stage, name) }

    /// Register a built-in max-length guardrail.
    ///
    /// Args:
    ///   max_input (int | None): Maximum characters allowed in the user message.
    ///   max_output (int | None): Maximum characters allowed in the LLM response.
    ///   strategy (str): ``"block"`` (default) or ``"truncate"``.
    ///   name (str): Human-readable name (default "max_length").
    #[pyo3(signature = (max_input=None, max_output=None, strategy="block", name="max_length"))]
    [fn add_max_length_guardrail(
        &self,
        py: Python<'_>,
        max_input: Option<usize>,
        max_output: Option<usize>,
        strategy: &str,
        name: &str,
    ) -> PyResult<()>] => { self.add_max_length_guardrail_impl(py, max_input, max_output, strategy, name) }

    /// Register the built-in PII redaction guardrail (emails, phones, SSNs, credit cards).
    ///
    /// Args:
    ///   stage (str): ``"input"``, ``"output"``, or ``"both"`` (default).
    ///   name (str): Human-readable name (default "pii_redact").
    #[pyo3(signature = (stage="both", name="pii_redact"))]
    [fn add_pii_guardrail(&self, py: Python<'_>, stage: &str, name: &str) -> PyResult<()>] => { self.add_pii_guardrail_impl(py, stage, name) }

    /// Open a realtime voice session with this client's credentials.
    ///
    /// Args:
    ///   config (dict): ``provider`` (``"openai"`` or ``"xai"``), ``model``, ``voice``,
    ///     ``instructions``, ``sample_rate``, ``server_vad``, ``base_url``, and ``tools``.
    ///     The config never carries an API key. OpenAI needs a realtime ``model``.
    ///   on_event (callable): Receives one dict per event on a background thread.
    ///     ``output_audio`` events carry PCM bytes under ``audio``.
    [fn voice_connect(
        &self,
        py: Python<'_>,
        config: Bound<'_, PyAny>,
        on_event: Py<PyAny>,
    ) -> PyResult<voice::PyVoiceSession>] => { self.voice_connect_impl(py, config, on_event) }

    /// Evaluate `state` with TypeSafe System One.
    ///
    /// Args:
    ///   state: Plain text or a JSON-serializable object.
    ///   questions: Map of question id to ``{type, instructions, criteria?}``.
    ///   model: Optional model id (default ``jev-latest``).
    #[pyo3(signature = (state, questions, model=None))]
    [fn system_one(
        &self,
        py: Python<'_>,
        state: Bound<'_, PyAny>,
        questions: Bound<'_, PyAny>,
        model: Option<String>,
    ) -> PyResult<Py<PyAny>>] => { self.system_one_impl(py, state, questions, model) }

    /// Evaluate `input` with the OpenAI Decisions API.
    ///
    /// Args:
    ///   input: Plain text or a JSON-serializable object.
    ///   questions: List of ``{type, name, instructions, ...}``.
    ///   model: Optional model id (default ``gpt-6-luna``).
    #[pyo3(signature = (input, questions, model=None))]
    [fn decisions(
        &self,
        py: Python<'_>,
        input: Bound<'_, PyAny>,
        questions: Bound<'_, PyAny>,
        model: Option<String>,
    ) -> PyResult<Py<PyAny>>] => { self.decisions_impl(py, input, questions, model) }

    /// Run a judge config and return the mapped verdict.
    ///
    /// Args:
    ///   config: Judge config object. See ``JudgeConfig``.
    ///   state: Plain text or a JSON-serializable object.
    ///   items: Optional list of ``{id, options?, levels?}`` for a repeat template.
    #[pyo3(signature = (config, state, items=None))]
    [fn judge(
        &self,
        py: Python<'_>,
        config: Bound<'_, PyAny>,
        state: Bound<'_, PyAny>,
        items: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>>] => { self.judge_impl(py, config, state, items) }

    /// Run a graph spec against a JSON object.
    ///
    /// Args:
    ///   spec: Graph spec. See ``GraphSpec`` in the Rust crate.
    ///   input: JSON object. Required keys come from the spec.
    ///
    /// Returns:
    ///   The JSON value at the spec output path.
    [fn run_graph(
        &self,
        py: Python<'_>,
        spec: Bound<'_, PyAny>,
        input: Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>>] => { self.run_graph_impl(py, spec, input) }

    /// Run a graph and return ``{"value", "mermaid"}``.
    ///
    /// ``mermaid`` is a flowchart of this run. A solid arrow was followed.
    /// A dotted arrow was not. The text does not include prompts or written values.
    [fn run_graph_traced(
        &self,
        py: Python<'_>,
        spec: Bound<'_, PyAny>,
        input: Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>>] => { self.run_graph_traced_impl(py, spec, input) }

    /// Transcribe audio bytes. The key comes from the provider environment variable.
    ///
    /// Args:
    ///   filename: Plain file name. A path is rejected.
    ///   audio: Audio bytes.
    ///   provider: ``xai`` (default), ``openai``, or ``groq``.
    ///
    /// Returns:
    ///   ``{provider, model, text, words}``.
    #[pyo3(signature = (filename, audio, provider="xai"))]
    [fn transcribe(
        &self,
        py: Python<'_>,
        filename: String,
        audio: Bound<'_, PyAny>,
        provider: &str,
    ) -> PyResult<Py<PyAny>>] => { self.transcribe_impl(py, filename, audio, provider) }

    /// Complete one turn and return a JSON object that matches `schema`.
    ///
    /// Args:
    ///   user_message: The user's message.
    ///   schema: ``{name, schema, description?, strict?}`` JSON object.
    /// A bad schema fails before any provider call. A bad object retries once.
    #[pyo3(signature = (user_message, schema, timeout_secs=None, connect_timeout_secs=None, request_id=None, reasoning_effort=None))]
    [fn complete_object(
        &self,
        user_message: String,
        schema: Bound<'_, PyAny>,
        timeout_secs: Option<u64>,
        connect_timeout_secs: Option<u64>,
        request_id: Option<String>,
        reasoning_effort: Option<String>,
    ) -> PyResult<Py<PyAny>>] => { self.complete_object_impl(user_message, schema, timeout_secs, connect_timeout_secs, request_id, reasoning_effort) }

    /// Register a TypeSafe System One guardrail. Fail-closed on upstream errors.
    ///
    /// Args:
    ///   policy: ``{questions, rules?, model?}`` JSON object.
    ///   stage: ``"input"``, ``"output"``, or ``"both"``.
    ///   name: Human-readable name.
    #[pyo3(signature = (policy, stage="both", name="typesafe"))]
    [fn add_typesafe_guardrail(
        &self,
        py: Python<'_>,
        policy: Bound<'_, PyAny>,
        stage: &str,
        name: &str,
    ) -> PyResult<()>] => { self.add_typesafe_guardrail_impl(py, policy, stage, name) }

    // ------------------------------------------------------------------
    // Agent convenience method
    // ------------------------------------------------------------------

    /// Run an agent spec against a user message, sharing this client's HTTP
    /// connection pool, hooks, and guardrails.
    ///
    /// Args:
    ///   spec (AgentSpec): The agent to run.
    ///   user_message (str): The user's message.
    ///   timeout_secs (int | None): Per-call timeout override.
    ///   connect_timeout_secs (int | None): Per-call connect timeout override.
    ///
    /// Returns:
    ///   CompletionOutcome
    #[pyo3(signature = (spec, user_message, timeout_secs=None, connect_timeout_secs=None, request_id=None))]
    [fn run_agent(
        &self,
        py: Python<'_>,
        spec: &PyAgentSpec,
        user_message: String,
        timeout_secs: Option<u64>,
        connect_timeout_secs: Option<u64>,
        request_id: Option<String>,
    ) -> PyResult<PyCompletionOutcome>] => { self.run_agent_impl(py, spec, user_message, timeout_secs, connect_timeout_secs, request_id) }

    // ------------------------------------------------------------------

    /// Run a single-turn completion with the registered tools.
    ///
    /// Args:
    ///   user_message (str): The user's message.
    ///   timeout_secs (int | None): Override total request timeout for this call only.
    ///   connect_timeout_secs (int | None): Override connect timeout for this call only.
    ///
    /// Returns:
    ///   CompletionOutcome
    #[pyo3(signature = (user_message, timeout_secs=None, connect_timeout_secs=None, request_id=None, reasoning_effort=None))]
    [fn complete(
        &self,
        py: Python<'_>,
        user_message: String,
        timeout_secs: Option<u64>,
        connect_timeout_secs: Option<u64>,
        request_id: Option<String>,
        reasoning_effort: Option<String>,
    ) -> PyResult<PyCompletionOutcome>] => { self.complete_impl(py, user_message, timeout_secs, connect_timeout_secs, request_id, reasoning_effort) }

    /// Run a completion with an explicit OpenAI-style ``messages`` list.
    ///
    /// Args:
    ///   messages (list[dict]): Roles ``user``, ``assistant``, ``tool``, etc.
    ///   timeout_secs (int | None): Override total request timeout for this call only.
    ///   connect_timeout_secs (int | None): Override connect timeout for this call only.
    ///   request_id (str | None): Optional correlation ID.
    ///
    /// Returns:
    ///   CompletionOutcome — ``messages`` attribute holds caller-visible history after the turn.
    #[pyo3(signature = (messages, timeout_secs=None, connect_timeout_secs=None, request_id=None))]
    [fn complete_messages(
        &self,
        py: Python<'_>,
        messages: Bound<'_, PyAny>,
        timeout_secs: Option<u64>,
        connect_timeout_secs: Option<u64>,
        request_id: Option<String>,
    ) -> PyResult<PyCompletionOutcome>] => { self.complete_messages_impl(py, messages, timeout_secs, connect_timeout_secs, request_id) }

    /// Stream a chat completion, calling `on_token` for each content delta.
    ///
    /// Unlike `complete()`, this method does **not** execute tool calls. It is intended
    /// for live token-by-token display.
    ///
    /// Args:
    ///   user_message (str): The user's message.
    ///   on_token (callable): Called with each text delta string as it arrives.
    ///   timeout_secs (int | None): Override total request timeout for this call only.
    ///   connect_timeout_secs (int | None): Override connect timeout for this call only.
    ///
    /// Returns:
    ///   StreamOutcome — full accumulated text, finish_reason, and optional usage.
    #[pyo3(signature = (user_message, on_token, timeout_secs=None, connect_timeout_secs=None, request_id=None))]
    [fn stream(
        &self,
        py: Python<'_>,
        user_message: String,
        on_token: Py<PyAny>,
        timeout_secs: Option<u64>,
        connect_timeout_secs: Option<u64>,
        request_id: Option<String>,
    ) -> PyResult<PyStreamOutcome>] => { self.stream_impl(py, user_message, on_token, timeout_secs, connect_timeout_secs, request_id) }

    /// Run a completion via the OpenAI Responses API (`/v1/responses`).
    #[pyo3(signature = (user_message, timeout_secs=None, connect_timeout_secs=None, request_id=None, reasoning_effort=None))]
    [fn complete_response(
        &self,
        py: Python<'_>,
        user_message: String,
        timeout_secs: Option<u64>,
        connect_timeout_secs: Option<u64>,
        request_id: Option<String>,
        reasoning_effort: Option<String>,
    ) -> PyResult<PyResponseOutcome>] => { self.complete_response_impl(py, user_message, timeout_secs, connect_timeout_secs, request_id, reasoning_effort) }

    /// Stream a Responses API completion; `on_token` receives text deltas.
    #[pyo3(signature = (user_message, on_token, timeout_secs=None, connect_timeout_secs=None, request_id=None))]
    [fn stream_response(
        &self,
        py: Python<'_>,
        user_message: String,
        on_token: Py<PyAny>,
        timeout_secs: Option<u64>,
        connect_timeout_secs: Option<u64>,
        request_id: Option<String>,
    ) -> PyResult<PyResponseStreamOutcome>] => { self.stream_response_impl(py, user_message, on_token, timeout_secs, connect_timeout_secs, request_id) }

    /// Connect an MCP server over stdio and register its tools.
    #[pyo3(signature = (command, args=None, env=None, prefix=None))]
    [fn connect_mcp_stdio(
        &self,
        py: Python<'_>,
        command: String,
        args: Option<Vec<String>>,
        env: Option<HashMap<String, String>>,
        prefix: Option<String>,
    ) -> PyResult<()>] => { self.connect_mcp_stdio_impl(py, command, args, env, prefix) }

    /// Connect an MCP server over streamable HTTP and register its tools.
    #[pyo3(signature = (url, prefix=None))]
    [fn connect_mcp_http(
        &self,
        py: Python<'_>,
        url: String,
        prefix: Option<String>,
    ) -> PyResult<()>] => { self.connect_mcp_http_impl(py, url, prefix) }

    /// Run multiple prompts concurrently as a batch.
    ///
    /// Args:
    ///   requests (list[PyBatchRequest]): List of batch requests to process.
    ///   max_concurrent (int): Maximum simultaneous in-flight requests (default 5).
    ///   error_strategy (str): One of "continue", "skip", "fail_fast" (default "continue").
    ///
    /// Returns:
    ///   PyBatchResponse
    #[pyo3(signature = (requests, max_concurrent=5, error_strategy="continue",
                        timeout_secs=None, connect_timeout_secs=None))]
    [fn batch(
        &self,
        py: Python<'_>,
        requests: Vec<PyRef<'_, PyBatchRequest>>,
        max_concurrent: usize,
        error_strategy: &str,
        timeout_secs: Option<u64>,
        connect_timeout_secs: Option<u64>,
    ) -> PyResult<PyBatchResponse>] => { self.batch_impl(py, requests, max_concurrent, error_strategy, timeout_secs, connect_timeout_secs) }
}

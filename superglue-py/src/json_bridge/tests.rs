use super::*;
use pyo3::types::PyDict;

#[test]
fn roundtrip_dict() {
    Python::initialize();
    Python::attach(|py| {
        let value = serde_json::json!({"a": 1, "b": ["x", null]});
        let py_obj = json_to_py(py, &value).unwrap();
        let back = py_to_json(py_obj).unwrap();
        assert_eq!(back, value);
    });
}

#[test]
fn tool_callback_dict() {
    Python::initialize();
    Python::attach(|py| {
        let code = c"def echo(args): return {'ok': True, 'n': args['n']}";
        let module = PyModule::from_code(py, code, c"test", c"test").unwrap();
        let echo = module.getattr("echo").unwrap();
        let args = {
            let d = PyDict::new(py);
            d.set_item("n", 42).unwrap();
            d.into_any()
        };
        let result = echo.call1((args,)).unwrap();
        let json = py_to_json(result).unwrap();
        assert_eq!(json, serde_json::json!({"ok": true, "n": 42}));
    });
}

#[test]
fn to_py_matches_json_to_py() {
    Python::initialize();
    Python::attach(|py| {
        let msgs = vec![
            superglue::openai::ChatMessage::text("system", "be concise"),
            superglue::openai::ChatMessage::text("user", "hello"),
        ];
        let direct = to_py(py, &msgs).unwrap();
        let dom_val = serde_json::to_value(&msgs).unwrap();
        let direct_json = py_to_json(direct).unwrap();
        let via_dom_json = py_to_json(json_to_py(py, &dom_val).unwrap()).unwrap();
        assert_eq!(direct_json, via_dom_json);
    });
}

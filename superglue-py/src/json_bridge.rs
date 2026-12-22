//! Direct `serde::Serialize` / `serde_json::Value` ↔ Python object conversion (no `json.loads`/`dumps`).

use pyo3::IntoPyObject;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use serde::Serialize;
use serde::ser::{
    self, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant, SerializeTuple,
    SerializeTupleStruct, SerializeTupleVariant,
};
use serde_json::{Map, Number, Value};

/// Serialize any `serde::Serialize` value directly into a Python object without building a `Value` DOM.
pub(crate) fn to_py<'py, T: Serialize + ?Sized>(
    py: Python<'py>,
    value: &T,
) -> PyResult<Bound<'py, PyAny>> {
    value.serialize(PySerializer { py }).map_err(|e| e.0)
}

#[derive(Debug)]
struct PySerError(PyErr);

impl std::fmt::Display for PySerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.0, f)
    }
}

impl std::error::Error for PySerError {}

impl ser::Error for PySerError {
    fn custom<T: std::fmt::Display>(msg: T) -> Self {
        Self(PyValueError::new_err(msg.to_string()))
    }
}

impl From<PyErr> for PySerError {
    fn from(err: PyErr) -> Self {
        Self(err)
    }
}

impl From<std::convert::Infallible> for PySerError {
    fn from(err: std::convert::Infallible) -> Self {
        match err {}
    }
}

#[derive(Clone, Copy)]
struct PySerializer<'py> {
    py: Python<'py>,
}

impl<'py> ser::Serializer for PySerializer<'py> {
    type Ok = Bound<'py, PyAny>;
    type Error = PySerError;

    type SerializeSeq = PySeqSerializer<'py>;
    type SerializeTuple = PySeqSerializer<'py>;
    type SerializeTupleStruct = PySeqSerializer<'py>;
    type SerializeTupleVariant = PyVariantSeqSerializer<'py>;
    type SerializeMap = PyMapSerializer<'py>;
    type SerializeStruct = PyStructSerializer<'py>;
    type SerializeStructVariant = PyVariantStructSerializer<'py>;

    fn serialize_bool(self, v: bool) -> Result<Self::Ok, Self::Error> {
        Ok(PyBool::new(self.py, v).to_owned().into_any())
    }

    fn serialize_i8(self, v: i8) -> Result<Self::Ok, Self::Error> {
        self.serialize_i64(i64::from(v))
    }

    fn serialize_i16(self, v: i16) -> Result<Self::Ok, Self::Error> {
        self.serialize_i64(i64::from(v))
    }

    fn serialize_i32(self, v: i32) -> Result<Self::Ok, Self::Error> {
        self.serialize_i64(i64::from(v))
    }

    fn serialize_i64(self, v: i64) -> Result<Self::Ok, Self::Error> {
        Ok(v.into_pyobject(self.py)?.into_any())
    }

    fn serialize_i128(self, v: i128) -> Result<Self::Ok, Self::Error> {
        Ok(v.into_pyobject(self.py)?.into_any())
    }

    fn serialize_u8(self, v: u8) -> Result<Self::Ok, Self::Error> {
        self.serialize_u64(u64::from(v))
    }

    fn serialize_u16(self, v: u16) -> Result<Self::Ok, Self::Error> {
        self.serialize_u64(u64::from(v))
    }

    fn serialize_u32(self, v: u32) -> Result<Self::Ok, Self::Error> {
        self.serialize_u64(u64::from(v))
    }

    fn serialize_u64(self, v: u64) -> Result<Self::Ok, Self::Error> {
        Ok(v.into_pyobject(self.py)?.into_any())
    }

    fn serialize_u128(self, v: u128) -> Result<Self::Ok, Self::Error> {
        Ok(v.into_pyobject(self.py)?.into_any())
    }

    fn serialize_f32(self, v: f32) -> Result<Self::Ok, Self::Error> {
        self.serialize_f64(f64::from(v))
    }

    fn serialize_f64(self, v: f64) -> Result<Self::Ok, Self::Error> {
        Ok(v.into_pyobject(self.py)?.into_any())
    }

    fn serialize_char(self, v: char) -> Result<Self::Ok, Self::Error> {
        let mut buf = [0u8; 4];
        self.serialize_str(v.encode_utf8(&mut buf))
    }

    fn serialize_str(self, v: &str) -> Result<Self::Ok, Self::Error> {
        Ok(v.into_pyobject(self.py)?.into_any())
    }

    fn serialize_bytes(self, v: &[u8]) -> Result<Self::Ok, Self::Error> {
        let list = PyList::empty(self.py);
        for &b in v {
            list.append(b)?;
        }
        Ok(list.into_any())
    }

    fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
        Ok(self.py.None().into_bound(self.py).into_any())
    }

    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }

    fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
        self.serialize_none()
    }

    fn serialize_unit_struct(self, _name: &'static str) -> Result<Self::Ok, Self::Error> {
        self.serialize_none()
    }

    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<Self::Ok, Self::Error> {
        self.serialize_str(variant)
    }

    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        let dict = PyDict::new(self.py);
        dict.set_item(variant, value.serialize(self)?)?;
        Ok(dict.into_any())
    }

    fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Ok(PySeqSerializer {
            py: self.py,
            list: PyList::empty(self.py),
        })
    }

    fn serialize_tuple(self, len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        self.serialize_seq(Some(len))
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        self.serialize_seq(Some(len))
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Ok(PyVariantSeqSerializer {
            py: self.py,
            variant,
            list: PyList::empty(self.py),
        })
    }

    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Ok(PyMapSerializer {
            py: self.py,
            dict: PyDict::new(self.py),
            next_key: None,
        })
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        Ok(PyStructSerializer {
            py: self.py,
            dict: PyDict::new(self.py),
        })
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Ok(PyVariantStructSerializer {
            py: self.py,
            variant,
            dict: PyDict::new(self.py),
        })
    }
}

struct PySeqSerializer<'py> {
    py: Python<'py>,
    list: Bound<'py, PyList>,
}

impl<'py> SerializeSeq for PySeqSerializer<'py> {
    type Ok = Bound<'py, PyAny>;
    type Error = PySerError;

    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.list
            .append(value.serialize(PySerializer { py: self.py })?)?;
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(self.list.into_any())
    }
}

impl<'py> SerializeTuple for PySeqSerializer<'py> {
    type Ok = Bound<'py, PyAny>;
    type Error = PySerError;

    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        SerializeSeq::serialize_element(self, value)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        SerializeSeq::end(self)
    }
}

impl<'py> SerializeTupleStruct for PySeqSerializer<'py> {
    type Ok = Bound<'py, PyAny>;
    type Error = PySerError;

    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        SerializeSeq::serialize_element(self, value)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        SerializeSeq::end(self)
    }
}

struct PyVariantSeqSerializer<'py> {
    py: Python<'py>,
    variant: &'static str,
    list: Bound<'py, PyList>,
}

impl<'py> SerializeTupleVariant for PyVariantSeqSerializer<'py> {
    type Ok = Bound<'py, PyAny>;
    type Error = PySerError;

    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.list
            .append(value.serialize(PySerializer { py: self.py })?)?;
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        let dict = PyDict::new(self.py);
        dict.set_item(self.variant, self.list)?;
        Ok(dict.into_any())
    }
}

struct PyMapSerializer<'py> {
    py: Python<'py>,
    dict: Bound<'py, PyDict>,
    next_key: Option<Bound<'py, PyAny>>,
}

impl<'py> SerializeMap for PyMapSerializer<'py> {
    type Ok = Bound<'py, PyAny>;
    type Error = PySerError;

    fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), Self::Error> {
        self.next_key = Some(key.serialize(PySerializer { py: self.py })?);
        Ok(())
    }

    fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        let key = self
            .next_key
            .take()
            .ok_or_else(|| PySerError(PyValueError::new_err("missing map key")))?;
        self.dict
            .set_item(key, value.serialize(PySerializer { py: self.py })?)?;
        Ok(())
    }

    fn serialize_entry<K: ?Sized + Serialize, V: ?Sized + Serialize>(
        &mut self,
        key: &K,
        value: &V,
    ) -> Result<(), Self::Error> {
        let py_key = key.serialize(PySerializer { py: self.py })?;
        let py_val = value.serialize(PySerializer { py: self.py })?;
        self.dict.set_item(py_key, py_val)?;
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(self.dict.into_any())
    }
}

struct PyStructSerializer<'py> {
    py: Python<'py>,
    dict: Bound<'py, PyDict>,
}

impl<'py> SerializeStruct for PyStructSerializer<'py> {
    type Ok = Bound<'py, PyAny>;
    type Error = PySerError;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.dict
            .set_item(key, value.serialize(PySerializer { py: self.py })?)?;
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(self.dict.into_any())
    }
}

struct PyVariantStructSerializer<'py> {
    py: Python<'py>,
    variant: &'static str,
    dict: Bound<'py, PyDict>,
}

impl<'py> SerializeStructVariant for PyVariantStructSerializer<'py> {
    type Ok = Bound<'py, PyAny>;
    type Error = PySerError;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.dict
            .set_item(key, value.serialize(PySerializer { py: self.py })?)?;
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        let outer = PyDict::new(self.py);
        outer.set_item(self.variant, self.dict)?;
        Ok(outer.into_any())
    }
}

pub(crate) fn json_to_py<'py>(py: Python<'py>, value: &Value) -> PyResult<Bound<'py, PyAny>> {
    match value {
        Value::Null => Ok(py.None().into_bound(py).into_any()),
        Value::Bool(b) => Ok(PyBool::new(py, *b).to_owned().into_any()),
        Value::Number(n) => number_to_py(py, n),
        Value::String(s) => {
            let py_str = s.into_pyobject(py)?;
            Ok(py_str.into_any())
        }
        Value::Array(arr) => {
            let list = PyList::empty(py);
            for item in arr {
                list.append(json_to_py(py, item)?)?;
            }
            Ok(list.into_any())
        }
        Value::Object(map) => {
            let dict = PyDict::new(py);
            for (k, v) in map {
                dict.set_item(k, json_to_py(py, v)?)?;
            }
            Ok(dict.into_any())
        }
    }
}

fn number_to_py<'py>(py: Python<'py>, n: &Number) -> PyResult<Bound<'py, PyAny>> {
    if let Some(i) = n.as_i64() {
        let py_int = i.into_pyobject(py)?;
        return Ok(py_int.into_any());
    }
    if let Some(u) = n.as_u64() {
        let py_int = u.into_pyobject(py)?;
        return Ok(py_int.into_any());
    }
    if let Some(f) = n.as_f64() {
        let py_float = f.into_pyobject(py)?;
        return Ok(py_float.into_any());
    }
    Ok(py.None().into_bound(py).into_any())
}

pub(crate) fn py_to_json(obj: Bound<'_, PyAny>) -> PyResult<Value> {
    if obj.is_none() {
        return Ok(Value::Null);
    }
    if obj.is_instance_of::<PyBool>() {
        return Ok(Value::Bool(obj.extract()?));
    }
    if let Ok(s) = obj.cast::<PyString>() {
        return Ok(Value::String(s.to_str()?.to_owned()));
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let mut map = Map::with_capacity(dict.len());
        for (k, v) in dict.iter() {
            let key = if let Ok(ks) = k.cast::<PyString>() {
                ks.to_str()?.to_owned()
            } else {
                k.extract::<String>()?
            };
            map.insert(key, py_to_json(v)?);
        }
        return Ok(Value::Object(map));
    }
    if let Ok(list) = obj.cast::<PyList>() {
        let mut arr = Vec::with_capacity(list.len());
        for item in list.iter() {
            arr.push(py_to_json(item)?);
        }
        return Ok(Value::Array(arr));
    }
    if let Ok(tuple) = obj.cast::<PyTuple>() {
        let mut arr = Vec::with_capacity(tuple.len());
        for item in tuple.iter() {
            arr.push(py_to_json(item)?);
        }
        return Ok(Value::Array(arr));
    }
    if obj.is_instance_of::<PyInt>() {
        if let Ok(i) = obj.extract::<i64>() {
            return Ok(Value::Number(i.into()));
        }
        let u = obj.extract::<u64>()?;
        return Ok(Value::Number(u.into()));
    }
    if obj.is_instance_of::<PyFloat>() {
        let f = obj.extract::<f64>()?;
        return Ok(Number::from_f64(f)
            .map(Value::Number)
            .unwrap_or(Value::Null));
    }
    Err(PyValueError::new_err(format!(
        "tool return value must be JSON-serializable (got {})",
        obj.get_type().name()?
    )))
}

#[cfg(test)]
mod tests {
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
}

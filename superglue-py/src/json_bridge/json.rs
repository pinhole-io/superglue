use super::*;

pub(super) struct PyStructSerializer<'py> {
    pub(super) py: Python<'py>,
    pub(super) dict: Bound<'py, PyDict>,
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

pub(super) struct PyVariantStructSerializer<'py> {
    pub(super) py: Python<'py>,
    pub(super) variant: &'static str,
    pub(super) dict: Bound<'py, PyDict>,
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

pub(super) fn number_to_py<'py>(py: Python<'py>, n: &Number) -> PyResult<Bound<'py, PyAny>> {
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

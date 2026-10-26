//! Direct Python/serde boundary. No text encoding on in-process batch calls.
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple},
};
use serde_json::Value;

pub fn extract(value: &Bound<'_, PyAny>) -> PyResult<Value> {
    if value.is_none() {
        return Ok(Value::Null);
    }
    if value.is_instance_of::<PyBool>() {
        return Ok(Value::Bool(value.extract()?));
    }
    if value.is_instance_of::<PyInt>() {
        return if let Ok(n) = value.extract::<i64>() {
            Ok(n.into())
        } else {
            Ok(value.extract::<u64>()?.into())
        };
    }
    if value.is_instance_of::<PyFloat>() {
        return serde_json::Number::from_f64(value.extract()?)
            .map(Value::Number)
            .ok_or_else(|| PyValueError::new_err("numbers must be finite"));
    }
    if value.is_instance_of::<PyString>() {
        return Ok(Value::String(value.extract()?));
    }
    if let Ok(dict) = value.cast::<PyDict>() {
        return dict
            .iter()
            .map(|(k, v)| Ok((k.extract::<String>()?, extract(&v)?)))
            .collect::<PyResult<_>>()
            .map(Value::Object);
    }
    if value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>() {
        return value
            .try_iter()?
            .map(|v| extract(&v?))
            .collect::<PyResult<_>>()
            .map(Value::Array);
    }
    Err(PyValueError::new_err(
        "expected public JSON-compatible values",
    ))
}

pub fn convert<'py>(py: Python<'py>, value: Value) -> PyResult<Bound<'py, PyAny>> {
    Ok(match value {
        Value::Null => py.None().into_bound(py),
        Value::Bool(n) => n.into_pyobject(py)?.to_owned().into_any(),
        Value::Number(n) => {
            if let Some(n) = n.as_i64() {
                n.into_pyobject(py)?.into_any()
            } else if let Some(n) = n.as_u64() {
                n.into_pyobject(py)?.into_any()
            } else {
                n.as_f64().unwrap().into_pyobject(py)?.into_any()
            }
        }
        Value::String(s) => s.into_pyobject(py)?.into_any(),
        Value::Array(values) => {
            let items = values
                .into_iter()
                .map(|v| convert(py, v))
                .collect::<PyResult<Vec<_>>>()?;
            PyList::new(py, items)?.into_any()
        }
        Value::Object(values) => {
            let dict = PyDict::new(py);
            for (key, value) in values {
                dict.set_item(key, convert(py, value)?)?;
            }
            dict.into_any()
        }
    })
}

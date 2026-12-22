//! Direct Python/serde boundary. No text encoding on in-process batch calls.
use pyo3::{
    exceptions::PyValueError,
    intern,
    prelude::*,
    sync::PyOnceLock,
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

use metro_sim::{
    application::agent::{PublicObservation, StepResult},
    game::{
        commands::{ActionPlan, CommandOutcome, GameCommand},
        stations::Shape,
    },
};

/// Decode command operands directly, preserving the serde boundary's strict keys.
pub fn plans(values: &Bound<'_, PyAny>) -> PyResult<Vec<ActionPlan>> {
    let mut result = Vec::new();
    for value in values.try_iter()? {
        let value = value?;
        let plan = value.cast::<PyDict>()?;
        if plan.len() != 1 {
            return Err(PyValueError::new_err("plan must contain only actions"));
        }
        let actions = plan
            .get_item("actions")?
            .ok_or_else(|| PyValueError::new_err("missing actions"))?;
        let mut commands = Vec::new();
        for value in actions.try_iter()? {
            let value = value?;
            let action = value.cast::<PyDict>()?;
            let get = |key: &str| {
                action
                    .get_item(key)?
                    .ok_or_else(|| PyValueError::new_err(format!("missing {key}")))
            };
            let kind: String = get("type")?.extract()?;
            let (command, fields) = match kind.as_str() {
                "wait" => (GameCommand::Wait, 1),
                "set_line" => (
                    GameCommand::SetLine {
                        line: get("line")?.extract()?,
                        stops: get("stops")?.extract()?,
                        closed: get("closed")?.extract()?,
                    },
                    4,
                ),
                "deploy_train" => (
                    GameCommand::DeployTrain {
                        line: get("line")?.extract()?,
                    },
                    2,
                ),
                "deploy_train_at" => (
                    GameCommand::DeployTrainAt {
                        line: get("line")?.extract()?,
                        from: get("from")?.extract()?,
                        to: get("to")?.extract()?,
                        fraction: get("fraction")?.extract()?,
                    },
                    5,
                ),
                "recall_train" => (
                    GameCommand::RecallTrain {
                        line: get("line")?.extract()?,
                    },
                    2,
                ),
                "attach_carriage" => (
                    GameCommand::AttachCarriage {
                        line: get("line")?.extract()?,
                    },
                    2,
                ),
                "attach_carriage_to" => (
                    GameCommand::AttachCarriageTo {
                        train: get("train")?.extract()?,
                    },
                    2,
                ),
                "move_train" => (
                    GameCommand::MoveTrain {
                        train: get("train")?.extract()?,
                        line: get("line")?.extract()?,
                    },
                    3,
                ),
                "move_train_to" => (
                    GameCommand::MoveTrainTo {
                        train: get("train")?.extract()?,
                        line: get("line")?.extract()?,
                        from: get("from")?.extract()?,
                        to: get("to")?.extract()?,
                        fraction: get("fraction")?.extract()?,
                    },
                    6,
                ),
                "move_carriage" => (
                    GameCommand::MoveCarriage {
                        train: get("train")?.extract()?,
                        index: get("index")?.extract()?,
                        target: get("target")?.extract()?,
                    },
                    4,
                ),
                "install_interchange" => (
                    GameCommand::InstallInterchange {
                        station: get("station")?.extract()?,
                    },
                    2,
                ),
                "choose_upgrade" => (
                    GameCommand::ChooseUpgrade {
                        index: get("index")?.extract()?,
                    },
                    2,
                ),
                _ => return Err(PyValueError::new_err("unknown command")),
            };
            if action.len() != fields {
                return Err(PyValueError::new_err("unexpected command fields"));
            }
            commands.push(command);
        }
        result.push(ActionPlan { actions: commands });
    }
    Ok(result)
}

pub fn observation<'py>(py: Python<'py>, row: &PublicObservation) -> PyResult<Bound<'py, PyDict>> {
    static SHAPES: PyOnceLock<[Py<PyString>; Shape::ALL.len()]> = PyOnceLock::new();
    let shapes = SHAPES.get_or_init(py, || {
        Shape::ALL.map(|shape| PyString::intern(py, &format!("{shape:?}")).unbind())
    });
    let name = |shape: &Shape| shapes[*shape as usize].bind(py);
    let dict = PyDict::new(py);
    macro_rules! fields {
        ($target:expr, $value:expr, $($field:ident),+) => {
            $( $target.set_item(intern!(py, stringify!($field)), &$value.$field)?; )+
        }
    }
    fields!(
        dict,
        row,
        schema_version,
        rules_version,
        tick,
        elapsed_seconds,
        score,
        terminal,
        upgrade_offers,
        revision
    );
    dict.set_item(intern!(py, "map"), format!("{:?}", row.map))?;
    dict.set_item(intern!(py, "mode"), format!("{:?}", row.mode))?;
    let stations = PyList::empty(py);
    for station in &row.stations {
        let d = PyDict::new(py);
        fields!(
            d,
            station,
            id,
            x,
            y,
            queue_visible_count,
            pressure,
            interchange
        );
        d.set_item(intern!(py, "shape"), name(&station.shape))?;
        d.set_item(
            intern!(py, "queue"),
            PyList::new(py, station.queue.iter().map(name))?,
        )?;
        stations.append(d)?;
    }
    dict.set_item(intern!(py, "stations"), stations)?;
    let lines = PyList::empty(py);
    for line in &row.lines {
        let d = PyDict::new(py);
        fields!(d, line, index, stops, closed);
        if let Some(room) = line.room {
            d.set_item(intern!(py, "room"), room)?;
        }
        lines.append(d)?;
    }
    dict.set_item(intern!(py, "lines"), lines)?;
    let trains = PyList::empty(py);
    for train in &row.trains {
        let d = PyDict::new(py);
        fields!(d, train, id, line, x, y, angle, carriages, shinkansen);
        if let Some(service) = &train.service {
            let info = PyDict::new(py);
            fields!(
                info,
                service,
                speed,
                placement_pending,
                passenger_service,
                retired_track,
                holds_tunnel,
                active,
                transferable,
                from,
                to,
                progress,
                eta
            );
            info.set_item(
                intern!(py, "excluded"),
                service
                    .excluded
                    .iter()
                    .map(|&(a, b)| [a, b])
                    .collect::<Vec<_>>(),
            )?;
            d.set_item(intern!(py, "service"), info)?;
        }
        d.set_item(
            intern!(py, "passengers"),
            train
                .passengers
                .iter()
                .map(|car| PyList::new(py, car.iter().map(name)))
                .collect::<PyResult<Vec<_>>>()?,
        )?;
        trains.append(d)?;
    }
    dict.set_item(intern!(py, "trains"), trains)?;
    let stock = PyDict::new(py);
    fields!(
        stock,
        row.stock,
        locomotives,
        carriages,
        tunnels,
        interchanges,
        unlocked_lines,
        shinkansens
    );
    dict.set_item(intern!(py, "stock"), stock)?;
    Ok(dict)
}
pub fn observations(py: Python<'_>, rows: &[PublicObservation]) -> PyResult<Py<PyAny>> {
    let result = PyList::empty(py);
    for row in rows {
        result.append(observation(py, row)?)?;
    }
    Ok(result.into_any().unbind())
}
pub fn steps(py: Python<'_>, rows: &[(usize, StepResult, CommandOutcome)]) -> PyResult<Py<PyAny>> {
    let result = PyDict::new(py);
    result.set_item("indices", rows.iter().map(|row| row.0).collect::<Vec<_>>())?;
    let observations = PyList::empty(py);
    let outcomes = PyList::empty(py);
    for (_, row, outcome) in rows {
        observations.append(observation(py, &row.observation)?)?;
        let value = PyDict::new(py);
        value.set_item("accepted", outcome.accepted)?;
        value.set_item("applied", outcome.applied)?;
        value.set_item("reason", &outcome.reason)?;
        outcomes.append(value)?;
    }
    result.set_item("observations", observations)?;
    result.set_item("outcomes", outcomes)?;
    result.set_item(
        "rewards",
        rows.iter().map(|row| row.1.reward).collect::<Vec<_>>(),
    )?;
    result.set_item(
        "terminals",
        rows.iter().map(|row| row.1.terminal).collect::<Vec<_>>(),
    )?;
    result.set_item(
        "truncated",
        rows.iter().map(|row| row.1.truncated).collect::<Vec<_>>(),
    )?;
    result.set_item(
        "executed_ticks",
        rows.iter()
            .map(|row| row.1.executed_ticks)
            .collect::<Vec<_>>(),
    )?;
    Ok(result.into_any().unbind())
}

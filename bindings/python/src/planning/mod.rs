//! Public proposal grammar and weight-independent preparation. Never reads a World.
pub mod afterstate;
mod catalog;
mod features;
pub mod london_tokens;
mod random;
mod route_context;
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyByteArray, PyBytes, PyDict},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Clone, Default, Deserialize)]
#[serde(default)]
pub struct Station {
    id: u64,
    x: f64,
    y: f64,
    shape: String,
    queue: Vec<String>,
    pressure: f64,
    interchange: bool,
}
#[derive(Clone, Default, Deserialize)]
#[serde(default)]
pub struct Line {
    index: usize,
    stops: Vec<u64>,
    closed: bool,
}
#[derive(Clone, Default, Deserialize)]
#[serde(default)]
pub struct Train {
    id: u64,
    line: usize,
    carriages: usize,
}
#[derive(Clone, Deserialize)]
#[serde(default)]
pub struct Stock {
    locomotives: usize,
    carriages: usize,
    interchanges: usize,
    tunnels: usize,
    unlocked_lines: usize,
}
impl Default for Stock {
    fn default() -> Self {
        Self {
            locomotives: 0,
            carriages: 0,
            interchanges: 0,
            tunnels: 0,
            unlocked_lines: 3,
        }
    }
}
#[derive(Clone, Default, Deserialize)]
#[serde(default)]
pub struct Observation {
    terminal: bool,
    elapsed_seconds: f64,
    upgrade_offers: Vec<String>,
    stations: Vec<Station>,
    lines: Vec<Line>,
    trains: Vec<Train>,
    stock: Stock,
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct Action {
    // Field order is the canonical sorted-key action representation used for
    // deterministic catalog selection and cross-language replay.
    #[serde(skip_serializing_if = "Option::is_none")]
    closed: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    line: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    station: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stops: Option<Vec<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    target: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    train: Option<u64>,
    #[serde(rename = "type")]
    kind: String,
}
impl Action {
    fn new(kind: &str) -> Self {
        Self {
            kind: kind.into(),
            ..Self::default()
        }
    }
    fn route(line: usize, stops: Vec<u64>, closed: bool) -> Self {
        Self {
            line: Some(line),
            stops: Some(stops),
            closed: Some(closed),
            ..Self::new("set_line")
        }
    }
    fn line(kind: &str, line: usize) -> Self {
        Self {
            line: Some(line),
            ..Self::new(kind)
        }
    }
    fn stops(&self) -> &[u64] {
        self.stops.as_deref().unwrap_or(&[])
    }
    fn segments(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        let stops = self.stops();
        let closing = self.closed == Some(true) && stops.len() > 2;
        stops
            .windows(2)
            .map(|pair| (pair[0], pair[1]))
            .chain(closing.then(|| (stops[stops.len() - 1], stops[0])))
    }
    fn object(&self) -> (&'static str, u64) {
        if let Some(n) = self.line {
            ("line", n as u64)
        } else if let Some(n) = self.station {
            ("station", n)
        } else if let Some(n) = self.train {
            ("train", n)
        } else {
            ("global", 0)
        }
    }
}
fn one() -> usize {
    1
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Candidate {
    #[serde(rename = "type")]
    kind: String,
    actions: Vec<Action>,
    family: String,
    #[serde(default = "one")]
    duration: usize,
    #[serde(default = "one")]
    grammar_version: usize,
    #[serde(skip_serializing_if = "BTreeMap::is_empty", default)]
    public_cost: BTreeMap<String, Value>,
}
impl Candidate {
    fn new(actions: Vec<Action>, family: &str, duration: usize) -> Self {
        Self {
            kind: "plan".into(),
            actions,
            family: family.into(),
            duration,
            grammar_version: 1,
            public_cost: BTreeMap::new(),
        }
    }
    fn key(&self) -> String {
        #[derive(Serialize)]
        struct Identity<'a> {
            actions: &'a [Action],
            duration: usize,
        }
        serde_json::to_string(&Identity {
            actions: &self.actions,
            duration: self.duration,
        })
        .expect("command keys contain only strings, integers and booleans")
    }
}

#[pyfunction]
pub fn action_catalog(
    py: Python<'_>,
    observation: &Bound<'_, PyAny>,
    limit: usize,
    state: Vec<u32>,
) -> PyResult<Py<PyAny>> {
    if !(1..=65536).contains(&limit) {
        return Err(PyValueError::new_err("action catalog needs 1..65536 slots"));
    }
    let source = crate::objects::extract(observation)?;
    let result = py
        .detach(move || -> Result<Value, String> {
            let obs = serde_json::from_value(source).map_err(|e| e.to_string())?;
            let actions = catalog::atomic(&obs, limit, random::Random::new(state)?);
            serde_json::to_value(actions).map_err(|e| e.to_string())
        })
        .map_err(PyValueError::new_err)?;
    Ok(crate::objects::convert(py, result)?.unbind())
}

#[pyfunction]
pub fn plan_catalog(
    py: Python<'_>,
    observation: &Bound<'_, PyAny>,
    limit: usize,
    state: Vec<u32>,
) -> PyResult<Py<PyAny>> {
    let source = crate::objects::extract(observation)?;
    let result = py
        .detach(move || -> Result<Value, String> {
            let obs: Observation =
                serde_json::from_value(source.clone()).map_err(|e| e.to_string())?;
            let rng = random::Random::new(state)?;
            let mut candidates = catalog::generate(&obs, limit, rng)?;
            if source
                .get("schema_version")
                .and_then(Value::as_u64)
                .unwrap_or(0)
                > 0
                && source.get("map").is_some()
                && !obs.terminal
                && obs.upgrade_offers.is_empty()
                && !candidates.is_empty()
            {
                catalog::costs(source, &mut candidates)?;
            }
            serde_json::to_value(candidates).map_err(|e| e.to_string())
        })
        .map_err(PyValueError::new_err)?;
    Ok(crate::objects::convert(py, result)?.unbind())
}

use metro_sim::application::agent::plan_cost::rail_graph::{Leg, RailGraph, Route, london_tracks};

#[pyfunction]
pub fn public_london_tracks(
    py: Python<'_>,
    points: Vec<[f32; 2]>,
    routes: Vec<Route>,
) -> PyResult<RailGraph> {
    py.detach(move || london_tracks(points, routes))
        .map_err(PyValueError::new_err)
}

type RailRequest = (Vec<[f32; 2]>, Vec<Route>);
type PackedTracks = (Py<PyBytes>, Vec<Leg>);

/// Each matrix is a contiguous (stations, stations, 4) buffer of native-endian f32.
#[pyfunction]
pub fn public_london_tracks_batch(
    py: Python<'_>,
    requests: Vec<RailRequest>,
) -> PyResult<Vec<PackedTracks>> {
    use rayon::prelude::*;

    let graphs = py
        .detach(move || {
            let compute = |(points, routes)| london_tracks(points, routes);
            if requests.len() < 2 || rayon::current_num_threads() == 1 {
                requests
                    .into_iter()
                    .map(compute)
                    .collect::<Result<Vec<_>, _>>()
            } else {
                requests.into_par_iter().map(compute).collect()
            }
        })
        .map_err(PyValueError::new_err)?;
    graphs
        .into_iter()
        .map(|(matrix, legs)| {
            let bytes = matrix.len() * matrix.len() * size_of::<[f32; 4]>();
            let rows = PyBytes::new_with(py, bytes, |out| {
                for (dst, value) in out
                    .chunks_exact_mut(4)
                    .zip(matrix.iter().flatten().flatten())
                {
                    dst.copy_from_slice(&value.to_ne_bytes());
                }
                Ok(())
            })?;
            Ok((rows.unbind(), legs))
        })
        .collect()
}

mod line_choices;
pub use line_choices::{LineEdits, LineSupport, public_line_choices};

/// Indices of plans passing the quantized public route preview, preserving
/// caller priority. A bounded result can stop at the first playable proposal.
/// `fast` uses rounded centerlines. `occupied` retains visible train crossings
/// on two-stop lines during the proposed edits.
#[pyfunction(signature = (observation, plans, *, limit = None, fast = false, occupied = false))]
pub fn public_route_choices(
    py: Python<'_>,
    observation: &Bound<'_, PyAny>,
    plans: &Bound<'_, PyAny>,
    limit: Option<usize>,
    fast: bool,
    occupied: bool,
) -> PyResult<Vec<usize>> {
    use metro_sim::application::agent::plan_cost::PublicRoutePreview;
    let source = crate::objects::extract(observation)?;
    let plans = crate::objects::plans(plans)?;
    py.detach(move || -> Result<_, String> {
        let view = serde_json::from_value(source).map_err(|e| e.to_string())?;
        let preview = if occupied {
            PublicRoutePreview::with_visible_occupied_tracks(&view)?
        } else {
            PublicRoutePreview::new(&view)?
        };
        Ok(plans
            .iter()
            .enumerate()
            .filter_map(|(i, p)| {
                (if fast {
                    preview.fast_allows(p)
                } else {
                    preview.allows(p)
                })
                .then_some(i)
            })
            .take(limit.unwrap_or(usize::MAX))
            .collect())
    })
    .map_err(PyValueError::new_err)
}

#[pyfunction(signature = (observation, candidates, identities, *, route_context = false))]
pub fn plan_features(
    py: Python<'_>,
    observation: &Bound<'_, PyAny>,
    candidates: &Bound<'_, PyAny>,
    identities: BTreeMap<(String, u64), i64>,
    route_context: bool,
) -> PyResult<Py<PyDict>> {
    let source = crate::objects::extract(observation)?;
    let actions = crate::objects::extract(candidates)?;
    let data = py
        .detach(move || -> Result<_, String> {
            let obs = serde_json::from_value(source).map_err(|e| e.to_string())?;
            let plans: Vec<Candidate> =
                serde_json::from_value(actions).map_err(|e| e.to_string())?;
            features::prepare(&obs, &plans, &identities, route_context)
        })
        .map_err(PyValueError::new_err)?;
    let dict = PyDict::new(py);
    for (name, bytes) in data {
        dict.set_item(name, PyByteArray::new(py, &bytes))?;
    }
    Ok(dict.unbind())
}

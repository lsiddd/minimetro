//! Episode-local service dispatch over visible queues, fleet and route geometry.
mod pressure;
mod routes;

use metro_sim::application::agent::{PublicObservation, plan_cost::PublicRoutePreview};
use metro_sim::game::commands::{ActionPlan, GameCommand};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::collections::HashSet;

#[pyclass]
pub struct DispatchSession {
    weights: Vec<f64>,
    interval: u64,
    occupied_tunnels: bool,
    last_edit: u64,
    refused: HashSet<String>,
    memory: routes::Memory,
}

#[pymethods]
impl DispatchSession {
    #[new]
    #[pyo3(signature = (weights, interval, *, occupied_tunnels = false))]
    fn new(weights: Vec<f64>, interval: u64, occupied_tunnels: bool) -> PyResult<Self> {
        if !(weights.len() == routes::DIM || weights.len() == routes::DIM + pressure::EXTRA_WEIGHTS)
            || weights.iter().any(|w| !w.is_finite())
        {
            return Err(PyValueError::new_err(
                "dispatch requires 33 finite weights or 48 with congestion features",
            ));
        }
        if interval == 0 {
            return Err(PyValueError::new_err(
                "dispatch requires a positive decision interval",
            ));
        }
        Ok(Self {
            weights,
            interval,
            occupied_tunnels,
            last_edit: 0,
            refused: HashSet::new(),
            memory: routes::Memory::default(),
        })
    }

    fn choose(&mut self, py: Python<'_>, observation: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let input = crate::objects::extract(observation)?;
        let action = py
            .detach(|| -> Result<_, String> {
                let observation: PublicObservation =
                    serde_json::from_value(input).map_err(|e| e.to_string())?;
                let lines = observation.lines.len();
                if lines > 7
                    || observation
                        .lines
                        .iter()
                        .enumerate()
                        .any(|(i, line)| line.index != i)
                    || observation.trains.iter().any(|t| t.line >= lines)
                {
                    return Err("dispatch observation has inconsistent public line indices".into());
                }
                let preview = if self.occupied_tunnels {
                    PublicRoutePreview::with_visible_occupied_tracks(&observation)?
                } else {
                    PublicRoutePreview::new(&observation)?
                };
                if observation.tick.saturating_sub(self.last_edit)
                    >= self.interval.saturating_mul(4)
                {
                    self.refused.clear();
                    self.last_edit = observation.tick;
                }
                let plan = routes::choose(
                    &observation,
                    &self.weights,
                    &self.refused,
                    &self.memory,
                    &preview,
                );
                serde_json::to_value(plan).map_err(|err| err.to_string())
            })
            .map_err(PyValueError::new_err)?;
        Ok(crate::objects::convert(py, action)?.unbind())
    }

    fn feedback(&mut self, tick: u64, proposal: &Bound<'_, PyAny>, accepted: bool) -> PyResult<()> {
        let plan: ActionPlan = serde_json::from_value(crate::objects::extract(proposal)?)
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        if accepted {
            if !matches!(plan.actions.first(), Some(GameCommand::Wait) | None) {
                self.memory.applied(tick, &plan);
                self.refused.clear();
                self.last_edit = tick;
            }
        } else {
            let key = serde_json::to_string(&plan)
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
            self.refused.insert(key);
        }
        Ok(())
    }
}

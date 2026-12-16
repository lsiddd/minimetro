//! Episode-local service dispatch over visible queues, fleet and route geometry.
mod pressure;
mod routes;
mod schedule;

use metro_sim::application::agent::{PublicObservation, plan_cost::PublicRoutePreview};
use metro_sim::game::commands::{ActionPlan, GameCommand};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::collections::HashSet;

const CONGESTION_DIM: usize = routes::DIM + pressure::EXTRA_WEIGHTS;
const ADAPTIVE_DIM: usize = CONGESTION_DIM + schedule::WEIGHTS;
const PLACEMENT_DIM: usize = ADAPTIVE_DIM + 2;

#[pyclass]
pub struct DispatchSession {
    weights: Vec<f64>,
    interval: u64,
    occupied_tunnels: bool,
    last_edit: u64,
    refused: HashSet<String>,
    memory: routes::Memory,
    schedule: Option<schedule::Schedule>,
    placement: routes::TrainPlacement,
}

#[pymethods]
impl DispatchSession {
    #[new]
    #[pyo3(signature = (weights, interval, *, occupied_tunnels = false))]
    fn new(mut weights: Vec<f64>, interval: u64, occupied_tunnels: bool) -> PyResult<Self> {
        if !matches!(
            weights.len(),
            routes::DIM | CONGESTION_DIM | ADAPTIVE_DIM | PLACEMENT_DIM
        ) || weights.iter().any(|w| !w.is_finite())
        {
            return Err(PyValueError::new_err(
                "dispatch requires 33 finite weights, 48 with congestion, 74 with timing or 76 with rail placement",
            ));
        }
        if interval == 0 {
            return Err(PyValueError::new_err(
                "dispatch requires a positive decision interval",
            ));
        }
        let placement = if weights.len() == PLACEMENT_DIM {
            let offsets = weights.split_off(ADAPTIVE_DIM);
            routes::TrainPlacement::from_offsets(offsets[0], offsets[1])
        } else {
            routes::TrainPlacement::from_offsets(0., 0.)
        };
        let schedule = if weights.len() == ADAPTIVE_DIM {
            schedule::Schedule::new(&weights.split_off(CONGESTION_DIM))
        } else {
            None
        };
        Ok(Self {
            weights,
            interval,
            occupied_tunnels,
            last_edit: 0,
            refused: HashSet::new(),
            memory: routes::Memory::default(),
            schedule,
            placement,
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
                let retry_ticks = if self.schedule.is_some() {
                    240
                } else {
                    self.interval.saturating_mul(4)
                };
                if observation.tick.saturating_sub(self.last_edit) >= retry_ticks {
                    self.refused.clear();
                    self.last_edit = observation.tick;
                }
                let service_due = self
                    .schedule
                    .as_mut()
                    .is_none_or(|s| s.service_due(&observation));
                let mut plan = if service_due {
                    let preview = if self.occupied_tunnels {
                        PublicRoutePreview::with_visible_occupied_tracks(&observation)?
                    } else {
                        PublicRoutePreview::new(&observation)?
                    };
                    routes::choose(
                        &observation,
                        &self.weights,
                        &self.refused,
                        &self.memory,
                        &preview,
                        self.placement,
                    )
                } else {
                    ActionPlan {
                        actions: vec![GameCommand::Wait],
                    }
                };
                if let Some(schedule) = &self.schedule {
                    plan = schedule.equipment(&observation, plan, &self.refused);
                }
                serde_json::to_value(plan).map_err(|err| err.to_string())
            })
            .map_err(PyValueError::new_err)?;
        Ok(crate::objects::convert(py, action)?.unbind())
    }

    fn feedback(&mut self, tick: u64, proposal: &Bound<'_, PyAny>, accepted: bool) -> PyResult<()> {
        let plan: ActionPlan = serde_json::from_value(crate::objects::extract(proposal)?)
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        if let Some(schedule) = self.schedule.as_mut() {
            schedule.feedback(tick, &plan, accepted);
        }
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

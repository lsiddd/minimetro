//! Typed simulation batches; all owner dispatch occurs in Rust with the GIL released.
mod dispatch;
mod objects;
mod owner;
mod planning;
use metro_sim::{
    application::agent::PublicObservation,
    game::{commands::ActionPlan, maps::CityMap},
};
use owner::{BatchData, Operation, Owner};
use pyo3::{exceptions::PyRuntimeError, prelude::*, types::PyBytes};

use std::{
    collections::HashSet,
    sync::{Arc, Mutex},
};

const MAX_SLOTS: usize = 256;
const MAX_CHECKPOINTS: usize = 64;

#[pyclass]
struct SimBatch {
    owners: Vec<Owner>,
    ranges: Vec<std::ops::Range<usize>>,
    size: usize,
    city: CityMap,
    public_fork: bool,
    // Serializes whole-batch operations. None denotes a closed batch.
    checkpoints: Mutex<Option<Vec<HashSet<u64>>>>,
}
impl SimBatch {
    fn spawn(
        size: usize,
        workers: usize,
        city: CityMap,
        public_fork: bool,
    ) -> Result<Self, String> {
        if !(1..=MAX_SLOTS).contains(&size) || !(1..=256).contains(&workers) {
            return Err("batch requires 1..256 seeds and workers".into());
        }
        let count = workers.min(size);
        let mut batch = Self {
            owners: Vec::new(),
            ranges: Vec::new(),
            size,
            city,
            public_fork,
            checkpoints: Mutex::new(Some(vec![HashSet::new(); size])),
        };
        let mut offset = 0;
        for index in 0..count {
            let width = size / count + usize::from(index < size % count);
            batch.owners.push(Owner::spawn(public_fork)?);
            batch.ranges.push(offset..offset + width);
            offset += width;
        }
        Ok(batch)
    }
    fn create(
        seeds: Vec<u64>,
        workers: usize,
        city: CityMap,
        observations: Option<Vec<PublicObservation>>,
    ) -> Result<Self, String> {
        if observations
            .as_ref()
            .is_some_and(|values| values.len() != 1 && values.len() != seeds.len())
        {
            return Err("provide one observation or one per seed".into());
        }
        let batch = Self::spawn(seeds.len(), workers, city, false)?;
        if let Some(values) = observations {
            batch.replace_scenarios(&values, &seeds)?;
        } else {
            batch.dispatch(batch.reset_ops(&seeds))?;
        }
        Ok(batch)
    }
    fn dispatch(&self, operations: Vec<Operation>) -> Result<Vec<BatchData>, String> {
        let mut state = self.checkpoints.lock().map_err(|_| "batch lock poisoned")?;
        let registered = state.as_mut().ok_or("simulator batch is closed")?;
        // Validate every slot before dispatch. An invalid token in one partition
        // must not release or restore a valid token in another.
        for (range, op) in self.ranges.iter().zip(&operations) {
            match op {
                Operation::Checkpoint if registered[range.start].len() >= MAX_CHECKPOINTS => {
                    return Err("checkpoint capacity reached; release unused checkpoints".into());
                }
                Operation::Restore(tokens) | Operation::Release(tokens)
                    if registered[range.clone()]
                        .iter()
                        .zip(tokens)
                        .any(|(slot, token)| !slot.contains(token)) =>
                {
                    return Err("unknown checkpoint token for simulator".into());
                }
                _ => {}
            }
        }
        // From here a worker failure closes the batch, so there is no registry
        // to roll back if a sibling has already applied the operation.
        for (range, op) in self.ranges.iter().zip(&operations) {
            match op {
                Operation::Release(tokens) => {
                    for (slot, token) in registered[range.clone()].iter_mut().zip(tokens) {
                        slot.remove(token);
                    }
                }
                Operation::Reset(..) => {
                    for slot in &mut registered[range.clone()] {
                        slot.clear();
                    }
                }
                _ => {}
            }
        }
        let values = self.exchange(operations, &mut state)?;
        let registered = state.as_mut().ok_or("simulator batch is closed")?;
        for (range, value) in self.ranges.iter().zip(&values) {
            if let BatchData::Tokens(tokens) = value {
                for (slot, token) in registered[range.clone()].iter_mut().zip(tokens) {
                    slot.insert(*token);
                }
            }
        }
        Ok(values)
    }
    fn exchange(
        &self,
        operations: Vec<Operation>,
        state: &mut Option<Vec<HashSet<u64>>>,
    ) -> Result<Vec<BatchData>, String> {
        // The batch lock permits one outstanding reply per owner. Always drain
        // sibling replies on error before another exchange can use the channels.
        let replies = self
            .owners
            .iter()
            .zip(operations)
            .map(|(owner, op)| match &op {
                Operation::Step {
                    entries,
                    potentials: false,
                    ..
                } if entries.is_empty() => None,
                Operation::TrainingRoot(None) => None,
                _ => Some(owner.enqueue(op)),
            })
            .collect::<Vec<_>>();
        let mut values = Vec::with_capacity(replies.len());
        let mut error = None;
        for reply in replies {
            let Some(reply) = reply else {
                values.push(BatchData::Empty);
                continue;
            };
            match reply.and_then(Owner::receive) {
                Ok(value) => values.push(value),
                Err(value) => {
                    error.get_or_insert(value);
                }
            }
        }
        if let Some(error) = error {
            *state = None;
            Owner::shutdown_all(&self.owners);
            return Err(error);
        }
        Ok(values)
    }
    fn replace_scenarios(&self, values: &[PublicObservation], seeds: &[u64]) -> Result<(), String> {
        let mut state = self.checkpoints.lock().map_err(|_| "batch lock poisoned")?;
        if state.is_none() {
            return Err("simulator batch is closed".into());
        }
        // Offscreen placement and inferred fleet totals can fail while building
        // a world. Keep every old world and snapshot until all owners are ready.
        let ops = self
            .ranges
            .iter()
            .map(|range| {
                Operation::StageScenario(
                    if values.len() == 1 {
                        values.to_vec()
                    } else {
                        values[range.clone()].to_vec()
                    },
                    seeds[range.clone()].to_vec(),
                )
            })
            .collect();
        let replies = self.exchange(ops, &mut state)?;
        let rejected = replies.into_iter().find_map(|reply| match reply {
            BatchData::InvalidScenario(reason) => Some(reason),
            _ => None,
        });
        let commit = rejected.is_none();
        self.exchange(
            self.owners
                .iter()
                .map(|_| Operation::FinishScenario { commit })
                .collect(),
            &mut state,
        )?;
        if let Some(reason) = rejected {
            return Err(reason);
        }
        for slot in state.as_mut().ok_or("simulator batch is closed")? {
            slot.clear();
        }
        Ok(())
    }
    fn reset_ops(&self, seeds: &[u64]) -> Vec<Operation> {
        self.ranges
            .iter()
            .map(|range| Operation::Reset(seeds[range.clone()].to_vec(), self.city))
            .collect()
    }
    fn observations(&self, operations: Vec<Operation>) -> Result<Vec<PublicObservation>, String> {
        let mut result = Vec::new();
        for value in self.dispatch(operations)? {
            if let BatchData::Observations(mut rows) = value {
                result.append(&mut rows)
            } else {
                return Err("unexpected owner response".into());
            }
        }
        Ok(result)
    }
    fn token_ops(&self, tokens: Vec<u64>, release: bool) -> Result<Vec<Operation>, String> {
        if tokens.len() != self.size {
            return Err("one checkpoint token per simulator is required".into());
        }
        Ok(self
            .ranges
            .iter()
            .map(|range| {
                if release {
                    Operation::Release(tokens[range.clone()].to_vec())
                } else {
                    Operation::Restore(tokens[range.clone()].to_vec())
                }
            })
            .collect())
    }
}
#[pymethods]
impl SimBatch {
    #[new]
    #[pyo3(signature=(seeds, workers=1, city="London"))]
    fn new(py: Python<'_>, seeds: Vec<u64>, workers: usize, city: &str) -> PyResult<Self> {
        let city = city
            .parse()
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("invalid city: {e}")))?;
        py.detach(|| Self::create(seeds, workers, city, None))
            .map_err(PyRuntimeError::new_err)
    }
    fn fork_training(
        &self,
        py: Python<'_>,
        slot: usize,
        seeds: Vec<u64>,
        workers: usize,
    ) -> PyResult<Self> {
        if slot >= self.size
            || !(2..=MAX_SLOTS).contains(&seeds.len())
            || seeds.iter().collect::<HashSet<_>>().len() != seeds.len()
        {
            return Err(PyRuntimeError::new_err(
                "training forks require a valid slot and 2..256 distinct seeds",
            ));
        }
        py.detach(|| -> Result<Self, String> {
            let batch = Self::spawn(seeds.len(), workers, self.city, false)?;
            let operations = self
                .ranges
                .iter()
                .map(|range| {
                    Operation::TrainingRoot(range.contains(&slot).then(|| slot - range.start))
                })
                .collect();
            let root = self
                .dispatch(operations)?
                .into_iter()
                .find_map(|reply| match reply {
                    BatchData::TrainingRoot(root) => Some(root),
                    _ => None,
                })
                .ok_or("missing training root")?;
            batch.dispatch(
                batch
                    .ranges
                    .iter()
                    .map(|range| {
                        Operation::ForkTraining(root.clone(), seeds[range.clone()].to_vec())
                    })
                    .collect(),
            )?;
            Ok(batch)
        })
        .map_err(PyRuntimeError::new_err)
    }
    /// Packed output is one immutable native-endian f32 matrix per city, in slot order.
    #[pyo3(signature=(*,packed=false))]
    fn training_entities<'py>(&self, py: Python<'py>, packed: bool) -> PyResult<Bound<'py, PyAny>> {
        let parts = py
            .detach(|| {
                self.dispatch(
                    self.owners
                        .iter()
                        .map(|_| Operation::TrainingEntities)
                        .collect(),
                )
            })
            .map_err(PyRuntimeError::new_err)?;
        let mut rows = Vec::with_capacity(self.size);
        for part in parts {
            if let BatchData::Critic(values) = part {
                rows.extend(values);
            }
        }
        if !packed {
            return rows.into_pyobject(py);
        }
        rows.into_iter()
            .map(|city| {
                let cells = city.as_flattened();
                PyBytes::new_with(py, size_of_val(cells), |out| {
                    for (dst, value) in out.chunks_exact_mut(size_of::<f32>()).zip(cells) {
                        dst.copy_from_slice(&value.to_ne_bytes());
                    }
                    Ok(())
                })
            })
            .collect::<PyResult<Vec<_>>>()?
            .into_pyobject(py)
    }

    /// Reward feedback only. No counters or hidden passengers enter the observation.
    fn training_potentials(&self, py: Python<'_>) -> PyResult<Vec<f64>> {
        let parts = py
            .detach(|| {
                self.dispatch(
                    self.owners
                        .iter()
                        .map(|_| Operation::TrainingPotentials)
                        .collect(),
                )
            })
            .map_err(PyRuntimeError::new_err)?;
        let mut result = Vec::with_capacity(self.size);
        for part in parts {
            if let BatchData::Potentials(values) = part {
                result.extend(values);
            }
        }
        Ok(result)
    }
    #[pyo3(signature=(controls=false))]
    fn observe_objects(&self, py: Python<'_>, controls: bool) -> PyResult<Py<PyAny>> {
        let rows = py
            .detach(|| {
                self.observations(
                    self.owners
                        .iter()
                        .map(|_| Operation::Observe(controls))
                        .collect(),
                )
            })
            .map_err(PyRuntimeError::new_err)?;
        objects::observations(py, &rows)
    }
    fn reset_objects(&self, py: Python<'_>, seeds: Vec<u64>) -> PyResult<Py<PyAny>> {
        if seeds.len() != self.size {
            return Err(PyRuntimeError::new_err("reset must preserve batch size"));
        }
        let rows = py
            .detach(|| self.observations(self.reset_ops(&seeds)))
            .map_err(PyRuntimeError::new_err)?;
        objects::observations(py, &rows)
    }
    /// Optional reward potentials cover every slot in batch order, including idle slots.
    #[pyo3(signature=(indices,plans,ticks,*,controls=false,events=false,potentials=false))]
    fn step_active(
        &self,
        indices: Vec<usize>,
        plans: &Bound<'_, PyAny>,
        ticks: Vec<u64>,
        controls: bool,
        events: bool,
        potentials: bool,
    ) -> PyResult<Py<PyAny>> {
        let py = plans.py();
        let plans = objects::plans(plans)?;
        let mut seen = [false; MAX_SLOTS];
        if indices.len() != plans.len()
            || indices.len() != ticks.len()
            || indices.len() > self.size
            || indices
                .iter()
                .any(|&i| i >= self.size || std::mem::replace(&mut seen[i], true))
            || ticks.iter().any(|n| *n > 1_000_000)
        {
            return Err(PyRuntimeError::new_err(
                "invalid active batch dimensions, slots or budgets",
            ));
        }
        let mut chunks = vec![Vec::new(); self.owners.len()];
        for ((index, plan), ticks) in indices.into_iter().zip(plans).zip(ticks) {
            let partition = self.ranges.partition_point(|range| range.end <= index);
            chunks[partition].push((index - self.ranges[partition].start, plan, ticks));
        }
        let results = py
            .detach(|| {
                self.dispatch(
                    chunks
                        .into_iter()
                        .map(|entries| Operation::Step {
                            entries,
                            controls,
                            events,
                            potentials,
                        })
                        .collect(),
                )
            })
            .map_err(PyRuntimeError::new_err)?;
        let mut rows = Vec::new();
        let mut feedback = Vec::new();
        for (partition, result) in results.into_iter().enumerate() {
            if let BatchData::Steps(entries, values) = result {
                feedback.extend(values);
                rows.extend(entries.into_iter().map(|(index, result, outcome)| {
                    (index + self.ranges[partition].start, result, outcome)
                }));
            }
        }
        rows.sort_by_key(|entry| entry.0);
        let output = objects::steps(py, &rows)?;
        if potentials {
            output.bind(py).set_item("potentials", feedback)?;
        }
        Ok(output)
    }
    #[staticmethod]
    #[pyo3(signature=(observations,seeds,workers=1))]
    fn scenario_from_objects(
        py: Python<'_>,
        observations: &Bound<'_, PyAny>,
        seeds: Vec<u64>,
        workers: usize,
    ) -> PyResult<Self> {
        let values = serde_json::from_value(objects::extract(observations)?)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        py.detach(|| Self::create(seeds, workers, CityMap::London, Some(values)))
            .map_err(PyRuntimeError::new_err)
    }
    fn replace_scenario_objects(
        &self,
        py: Python<'_>,
        observations: &Bound<'_, PyAny>,
        seeds: Vec<u64>,
    ) -> PyResult<()> {
        let values: Vec<PublicObservation> =
            serde_json::from_value(objects::extract(observations)?)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        if seeds.len() != self.size || (values.len() != 1 && values.len() != self.size) {
            return Err(PyRuntimeError::new_err(
                "scenario replacement must preserve batch size",
            ));
        }
        py.detach(|| self.replace_scenarios(&values, &seeds))
            .map_err(PyRuntimeError::new_err)
    }
    fn checkpoint(&self, py: Python<'_>) -> PyResult<Vec<u64>> {
        let results = py
            .detach(|| self.dispatch(self.owners.iter().map(|_| Operation::Checkpoint).collect()))
            .map_err(PyRuntimeError::new_err)?;
        Ok(results
            .into_iter()
            .flat_map(|value| {
                if let BatchData::Tokens(tokens) = value {
                    tokens
                } else {
                    Vec::new()
                }
            })
            .collect())
    }
    fn release(&self, py: Python<'_>, tokens: Vec<u64>) -> PyResult<()> {
        let ops = self
            .token_ops(tokens, true)
            .map_err(PyRuntimeError::new_err)?;
        py.detach(|| self.dispatch(ops).map(|_| ()))
            .map_err(PyRuntimeError::new_err)
    }
    fn restore_objects(&self, py: Python<'_>, tokens: Vec<u64>) -> PyResult<Py<PyAny>> {
        let ops = self
            .token_ops(tokens, false)
            .map_err(PyRuntimeError::new_err)?;
        let rows = py
            .detach(|| self.observations(ops))
            .map_err(PyRuntimeError::new_err)?;
        objects::observations(py, &rows)
    }
    fn close(&self, py: Python<'_>) {
        py.detach(|| {
            let mut state = self
                .checkpoints
                .lock()
                .unwrap_or_else(|lock| lock.into_inner());
            if self.public_fork && state.is_some() {
                let clear = self.owners.iter().map(|_| Operation::Clear).collect();
                if self.exchange(clear, &mut state).is_ok() {
                    Owner::park_all(&self.owners);
                }
            }
            *state = None;
            Owner::shutdown_all(&self.owners);
        });
    }
}
#[pyfunction]
fn public_structure_compatible(
    before: &Bound<'_, PyAny>,
    after: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    let observation = |value| -> PyResult<PublicObservation> {
        serde_json::from_value(objects::extract(value)?)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    };
    Ok(observation(before)?.structure_compatible(&observation(after)?))
}

/// Create independent hypotheses from the player's sensor, never from a live slot.
#[pyfunction]
#[pyo3(signature=(observation,seeds,workers=1))]
fn fork_public_belief(
    py: Python<'_>,
    observation: &Bound<'_, PyAny>,
    seeds: Vec<u64>,
    workers: usize,
) -> PyResult<SimBatch> {
    let root: PublicObservation = serde_json::from_value(objects::extract(observation)?)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    py.detach(move || -> Result<SimBatch, String> {
        let batch = SimBatch::spawn(seeds.len(), workers, root.map, true)?;
        let root = Arc::new(root);
        // No previous batch is exposed here. Failure can discard every partition
        // directly, so only replacement of live scenarios needs staging.
        let operations = batch
            .ranges
            .iter()
            .map(|range| Operation::ForkPublic(root.clone(), seeds[range.clone()].to_vec()))
            .collect();
        batch.dispatch(operations)?;
        Ok(batch)
    })
    .map_err(PyRuntimeError::new_err)
}

#[pyfunction]
fn public_plan_costs(
    py: Python<'_>,
    observation_json: String,
    plans_json: String,
) -> PyResult<String> {
    py.detach(|| -> Result<String, String> {
        let observation: PublicObservation =
            serde_json::from_str(&observation_json).map_err(|e| e.to_string())?;
        let plans: Vec<ActionPlan> =
            serde_json::from_str(&plans_json).map_err(|e| e.to_string())?;
        let costs =
            metro_sim::application::agent::plan_cost::public_plan_costs(&observation, &plans)?;
        serde_json::to_string(&costs).map_err(|e| e.to_string())
    })
    .map_err(PyRuntimeError::new_err)
}

#[pymodule]
fn minimetro_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<SimBatch>()?;
    module.add_function(wrap_pyfunction!(fork_public_belief, module)?)?;
    module.add_class::<dispatch::DispatchSession>()?;
    module.add_function(wrap_pyfunction!(
        planning::afterstate::afterstate_features,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        planning::london_tokens::london_entity_rows,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(planning::action_catalog, module)?)?;
    module.add_function(wrap_pyfunction!(planning::plan_catalog, module)?)?;
    module.add_function(wrap_pyfunction!(planning::plan_features, module)?)?;
    module.add_function(wrap_pyfunction!(planning::public_london_tracks, module)?)?;
    module.add_function(wrap_pyfunction!(
        planning::public_london_tracks_batch,
        module
    )?)?;
    module.add_class::<planning::LineEdits>()?;
    module.add_class::<planning::LineSupport>()?;
    module.add_function(wrap_pyfunction!(planning::public_line_choices, module)?)?;
    module.add_function(wrap_pyfunction!(planning::public_route_choices, module)?)?;
    module.add_function(wrap_pyfunction!(
        planning::afterstate::public_scenario_choice,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(public_plan_costs, module)?)?;
    module.add_function(wrap_pyfunction!(public_structure_compatible, module)?)?;
    module.add("API_VERSION", 11)?;
    module.add("RULES_VERSION", metro_sim::game::RULES_VERSION)?;
    Ok(())
}

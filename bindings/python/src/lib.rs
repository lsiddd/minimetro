//! Bevy Apps are created, used and dropped on their owning Rust thread. Python
//! exchanges public Python objects per batch; legacy JSON methods remain compatible.
mod objects;
mod planning;

use mini_metro::{
    application::agent::{
        ExactCheckpoint, PublicObservation, ScenarioFactory, Simulator, StepResult,
    },
    game::commands::{ActionPlan, GameCommand},
};
use pyo3::{exceptions::PyRuntimeError, prelude::*};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc::{self, Sender},
    },
    thread::JoinHandle,
};

fn decode_observations(value: Value) -> Result<Vec<PublicObservation>, String> {
    if value.is_array() {
        serde_json::from_value(value).map_err(|e| e.to_string())
    } else {
        serde_json::from_value(value)
            .map(|v| vec![v])
            .map_err(|e| e.to_string())
    }
}

static NEXT_CHECKPOINT: AtomicU64 = AtomicU64::new(1);

type Reply = Result<Value, String>;
enum Operation {
    Reset(Vec<u64>),
    Observe,
    Step(Vec<ActionPlan>, Vec<u64>),
    Scenario(Vec<PublicObservation>, Vec<u64>),
    Checkpoint,
    Restore(Vec<u64>),
    Shutdown,
}
struct Request {
    operation: Operation,
    reply: Sender<Reply>,
}

#[pyclass]
struct SimBatch {
    sender: Mutex<Option<Sender<Request>>>,
    owner: Mutex<Option<JoinHandle<()>>>,
}
impl SimBatch {
    fn spawn() -> Result<Self, String> {
        let (sender, receiver) = mpsc::channel::<Request>();
        let owner = std::thread::Builder::new().name("minimetro-sim-owner".into()).spawn(move || {
            let mut simulations = Vec::<Simulator>::new();
            let mut last_observations = Vec::<Option<PublicObservation>>::new();
            let mut checkpoints = HashMap::<u64,ExactCheckpoint>::new();
            while let Ok(request) = receiver.recv() {
                if matches!(request.operation,Operation::Shutdown) { break; }
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Reply {
                    match request.operation {
                        Operation::Reset(seeds) => {
                            if seeds.is_empty() || seeds.len()>256 { return Err("batch needs 1..256 seeds".into()); }
                            simulations = seeds.into_iter().map(Simulator::new).collect();
                            checkpoints.clear();
                            last_observations = simulations.iter_mut().map(|simulator|Some(simulator.observe())).collect();
                            Ok(json!(last_observations))
                        },
                        Operation::Observe => {
                            for (simulator,observation) in simulations.iter_mut().zip(&mut last_observations) {
                                if observation.is_none() { *observation=Some(simulator.observe()); }
                            }
                            Ok(json!(last_observations))
                        },
                        Operation::Step(plans,ticks) => {
                            if ticks.iter().any(|n| *n>1_000_000) { return Err("step tick budget exceeds 1000000".into()); }
                            if ticks.len()!=1 && ticks.len()!=simulations.len() { return Err("provide one tick budget or one per simulator".into()); }
                            if plans.len()!=simulations.len() { return Err("one plan is required per simulator".into()); }
                            let mut outcomes=Vec::new(); let mut results=Vec::new();
                            for (index,(simulator,plan)) in simulations.iter_mut().zip(&plans).enumerate() {
                                outcomes.push(simulator.apply_plan(plan));
                                let count=ticks[if ticks.len()==1 {0}else{index}];
                                // Inactive slots and completed hold chunks only submit Wait.
                                // The owner is the world's sole mutator, so their last public
                                // snapshot remains valid; Python still receives fresh objects.
                                let cached = if count==0 && plan.actions.iter().all(|action|matches!(action,GameCommand::Wait)) {
                                    last_observations[index].as_ref()
                                } else { None };
                                let result=if let Some(observation)=cached {
                                    StepResult { observation:observation.clone(), reward:0., terminal:observation.terminal,
                                        truncated:false, executed_ticks:0 }
                                } else {
                                    let result=simulator.advance_ticks(count);
                                    last_observations[index]=Some(result.observation.clone());
                                    result
                                };
                                results.push(result);
                            }
                            Ok(json!({"observations":results.iter().map(|r| &r.observation).collect::<Vec<_>>(),
                                "rewards":results.iter().map(|r| r.reward).collect::<Vec<_>>(),
                                "terminals":results.iter().map(|r| r.terminal).collect::<Vec<_>>(),
                                "truncated":results.iter().map(|r| r.truncated).collect::<Vec<_>>(),
                                "executed_ticks":results.iter().map(|r| r.executed_ticks).collect::<Vec<_>>(),
                                "outcomes":outcomes}))
                        },
                        Operation::Scenario(observations,seeds) => {
                            if seeds.is_empty() || seeds.len()>256 { return Err("scenario batch needs 1..256 seeds".into()); }
                            if observations.len()!=1 && observations.len()!=seeds.len() {
                                return Err("provide one public observation or one per scenario seed".into());
                            }
                            let mut next=Vec::with_capacity(seeds.len());
                            for (index,seed) in seeds.into_iter().enumerate() {
                                next.push(ScenarioFactory::from_public(&observations[if observations.len()==1 {0}else{index}],seed)?);
                            }
                            simulations=next; last_observations=vec![None;simulations.len()]; checkpoints.clear(); Ok(Value::Null)
                        },
                        Operation::Checkpoint => {
                            last_observations.fill(None);
                            let mut tokens=Vec::new();
                            for simulator in &mut simulations {
                                let token=NEXT_CHECKPOINT.fetch_update(Ordering::Relaxed, Ordering::Relaxed,
                                    |value|value.checked_add(1)).map_err(|_|"checkpoint token space exhausted")?;
                                checkpoints.insert(token,simulator.exact_checkpoint()); tokens.push(token);
                            }
                            Ok(json!(tokens))
                        },
                        Operation::Restore(tokens) => {
                            if tokens.len()!=simulations.len() { return Err("one checkpoint token is required per simulator".into()); }
                            if tokens.iter().any(|token|!checkpoints.contains_key(token)) { return Err("unknown checkpoint token".into()); }
                            for (simulator,token) in simulations.iter_mut().zip(tokens) { simulator.restore(&checkpoints[&token]); }
                            last_observations = simulations.iter_mut().map(|simulator|Some(simulator.observe())).collect();
                            Ok(json!(last_observations))
                        },
                        Operation::Shutdown => unreachable!(),
                    }
                }));
                let panicked = result.is_err();
                let result = result.unwrap_or_else(|panic| Err(panic.downcast_ref::<String>().cloned()
                    .or_else(||panic.downcast_ref::<&str>().map(|s|s.to_string())).unwrap_or_else(||"simulator panic".into())));
                let _=request.reply.send(result);
                // A panic may have interrupted an App mutation. Do not expose
                // that partially advanced batch to another caller.
                if panicked { break; }
            }
        }).map_err(|error|format!("start simulator owner thread: {error}"))?;
        Ok(Self {
            sender: Mutex::new(Some(sender)),
            owner: Mutex::new(Some(owner)),
        })
    }
    fn request(&self, operation: Operation) -> Reply {
        let (reply, receiver) = mpsc::channel();
        self.sender
            .lock()
            .map_err(|_| "simulator owner lock poisoned".to_owned())?
            .as_ref()
            .ok_or("simulator batch is closed")?
            .send(Request { operation, reply })
            .map_err(|_| "simulator worker stopped".to_owned())?;
        receiver
            .recv()
            .map_err(|_| "simulator worker stopped before replying".to_owned())?
    }
    fn serialized(&self, operation: Operation) -> Result<String, String> {
        serde_json::to_string(&self.request(operation)?).map_err(|e| e.to_string())
    }
    fn shutdown(&self) {
        if let Some(sender) = self
            .sender
            .lock()
            .unwrap_or_else(|lock| lock.into_inner())
            .take()
        {
            let (reply, _) = mpsc::channel();
            let _ = sender.send(Request {
                operation: Operation::Shutdown,
                reply,
            });
        }
        if let Some(owner) = self
            .owner
            .lock()
            .unwrap_or_else(|lock| lock.into_inner())
            .take()
        {
            let _ = owner.join();
        }
    }
}
impl Drop for SimBatch {
    fn drop(&mut self) {
        self.shutdown();
    }
}
#[pymethods]
impl SimBatch {
    #[new]
    fn new(py: Python<'_>, seeds: Vec<u64>) -> PyResult<Self> {
        py.detach(move || {
            let batch = Self::spawn().map_err(PyRuntimeError::new_err)?;
            batch
                .request(Operation::Reset(seeds))
                .map_err(PyRuntimeError::new_err)?;
            Ok(batch)
        })
    }
    fn reset(&self, py: Python<'_>, seeds: Vec<u64>) -> PyResult<String> {
        py.detach(|| self.serialized(Operation::Reset(seeds)))
            .map_err(PyRuntimeError::new_err)
    }
    fn reset_objects(&self, py: Python<'_>, seeds: Vec<u64>) -> PyResult<Py<PyAny>> {
        let result = py
            .detach(|| self.request(Operation::Reset(seeds)))
            .map_err(PyRuntimeError::new_err)?;
        Ok(objects::convert(py, result)?.unbind())
    }
    fn observe_objects(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let result = py
            .detach(|| self.request(Operation::Observe))
            .map_err(PyRuntimeError::new_err)?;
        Ok(objects::convert(py, result)?.unbind())
    }
    fn step_objects(
        &self,
        py: Python<'_>,
        plans: &Bound<'_, PyAny>,
        ticks: Vec<u64>,
    ) -> PyResult<Py<PyAny>> {
        let plans = serde_json::from_value(objects::extract(plans)?)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let result = py
            .detach(|| self.request(Operation::Step(plans, ticks)))
            .map_err(PyRuntimeError::new_err)?;
        Ok(objects::convert(py, result)?.unbind())
    }
    #[staticmethod]
    fn scenario_from_objects(
        py: Python<'_>,
        observations: &Bound<'_, PyAny>,
        seeds: Vec<u64>,
    ) -> PyResult<Self> {
        let values = decode_observations(objects::extract(observations)?)
            .map_err(PyRuntimeError::new_err)?;
        py.detach(move || {
            let batch = Self::spawn().map_err(PyRuntimeError::new_err)?;
            batch
                .request(Operation::Scenario(values, seeds))
                .map_err(PyRuntimeError::new_err)?;
            Ok(batch)
        })
    }
    fn replace_scenario_objects(
        &self,
        py: Python<'_>,
        observations: &Bound<'_, PyAny>,
        seeds: Vec<u64>,
    ) -> PyResult<()> {
        let values = decode_observations(objects::extract(observations)?)
            .map_err(PyRuntimeError::new_err)?;
        py.detach(|| self.request(Operation::Scenario(values, seeds)).map(|_| ()))
            .map_err(PyRuntimeError::new_err)
    }
    /// Wait until all owned Apps are dropped on their owner thread.
    fn close(&self, py: Python<'_>) {
        py.detach(|| self.shutdown());
    }
    fn observe(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| self.serialized(Operation::Observe))
            .map_err(PyRuntimeError::new_err)
    }
    fn step(&self, py: Python<'_>, plans_json: String, n_ticks: u64) -> PyResult<String> {
        py.detach(|| {
            self.serialized(Operation::Step(
                serde_json::from_str(&plans_json).map_err(|e| e.to_string())?,
                vec![n_ticks],
            ))
        })
        .map_err(PyRuntimeError::new_err)
    }
    /// Advance each scenario by its own remaining budget, so upgrade boundaries
    /// cannot silently shorten one candidate's comparison horizon.
    fn step_each(&self, py: Python<'_>, plans_json: String, n_ticks: Vec<u64>) -> PyResult<String> {
        py.detach(|| {
            self.serialized(Operation::Step(
                serde_json::from_str(&plans_json).map_err(|e| e.to_string())?,
                n_ticks,
            ))
        })
        .map_err(PyRuntimeError::new_err)
    }
    /// Bootstrap scenarios use only public data and independent own seeds.
    #[staticmethod]
    fn scenario_from_observations(
        py: Python<'_>,
        observations_json: String,
        seeds: Vec<u64>,
    ) -> PyResult<Self> {
        py.detach(move || {
            let batch = Self::spawn().map_err(PyRuntimeError::new_err)?;
            batch
                .request(Operation::Scenario(
                    decode_observations(
                        serde_json::from_str(&observations_json)
                            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
                    )
                    .map_err(PyRuntimeError::new_err)?,
                    seeds,
                ))
                .map_err(PyRuntimeError::new_err)?;
            Ok(batch)
        })
    }
    /// Reconstruct new approximate worlds while retaining the same owner thread.
    fn replace_scenarios(
        &self,
        py: Python<'_>,
        observations_json: String,
        seeds: Vec<u64>,
    ) -> PyResult<()> {
        py.detach(|| {
            self.request(Operation::Scenario(
                decode_observations(
                    serde_json::from_str(&observations_json).map_err(|e| e.to_string())?,
                )?,
                seeds,
            ))
            .map(|_| ())
        })
        .map_err(PyRuntimeError::new_err)
    }
    /// Privileged collector/replay API. Tokens belong to this batch only.
    fn checkpoint(&self, py: Python<'_>) -> PyResult<Vec<u64>> {
        py.detach(|| {
            self.request(Operation::Checkpoint)
                .and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string()))
        })
        .map_err(PyRuntimeError::new_err)
    }
    fn restore(&self, py: Python<'_>, tokens: Vec<u64>) -> PyResult<String> {
        py.detach(|| self.serialized(Operation::Restore(tokens)))
            .map_err(PyRuntimeError::new_err)
    }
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
            mini_metro::application::agent::plan_cost::public_plan_costs(&observation, &plans)?;
        serde_json::to_string(&costs).map_err(|e| e.to_string())
    })
    .map_err(PyRuntimeError::new_err)
}

#[pymodule]
fn minimetro_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<SimBatch>()?;
    module.add_function(wrap_pyfunction!(planning::plan_catalog, module)?)?;
    module.add_function(wrap_pyfunction!(planning::plan_features, module)?)?;
    module.add_function(wrap_pyfunction!(public_plan_costs, module)?)?;
    module.add("API_VERSION", 1)?;
    Ok(())
}

//! Bevy Apps are created, used and dropped on their owning Rust thread. Python
//! exchanges one JSON document per batch, never a call for each simulation tick.
use mini_metro::{
    application::agent::{ExactCheckpoint, PublicObservation, ScenarioFactory, Simulator},
    game::commands::ActionPlan,
};
use pyo3::{exceptions::PyRuntimeError, prelude::*};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    sync::mpsc::{self, Sender},
};

type Reply = Result<Value, String>;
enum Operation {
    Reset(Vec<u64>),
    Observe,
    Step(String, Vec<u64>),
    Scenario(String, Vec<u64>),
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
    sender: Sender<Request>,
}
impl SimBatch {
    fn spawn() -> Self {
        let (sender, receiver) = mpsc::channel::<Request>();
        std::thread::Builder::new().name("minimetro-sim-owner".into()).spawn(move || {
            let mut simulations = Vec::<Simulator>::new();
            let mut checkpoints = HashMap::<u64,ExactCheckpoint>::new();
            let mut next_checkpoint = 1_u64;
            while let Ok(request) = receiver.recv() {
                if matches!(request.operation,Operation::Shutdown) { break; }
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Reply {
                    match request.operation {
                        Operation::Reset(seeds) => {
                            if seeds.is_empty() || seeds.len()>256 { return Err("batch needs 1..256 seeds".into()); }
                            simulations = seeds.into_iter().map(Simulator::new).collect();
                            checkpoints.clear();
                            Ok(json!(simulations.iter_mut().map(Simulator::observe).collect::<Vec<_>>()))
                        },
                        Operation::Observe => Ok(json!(simulations.iter_mut().map(Simulator::observe).collect::<Vec<_>>())),
                        Operation::Step(source,ticks) => {
                            if ticks.iter().any(|n| *n>1_000_000) { return Err("step tick budget exceeds 1000000".into()); }
                            if ticks.len()!=1 && ticks.len()!=simulations.len() { return Err("provide one tick budget or one per simulator".into()); }
                            let plans:Vec<ActionPlan> = serde_json::from_str(&source).map_err(|e| e.to_string())?;
                            if plans.len()!=simulations.len() { return Err("one plan is required per simulator".into()); }
                            let mut outcomes=Vec::new(); let mut results=Vec::new();
                            for (index,(simulator,plan)) in simulations.iter_mut().zip(&plans).enumerate() {
                                outcomes.push(simulator.apply_plan(plan));
                                results.push(simulator.advance_ticks(ticks[if ticks.len()==1 {0}else{index}]));
                            }
                            Ok(json!({"observations":results.iter().map(|r| &r.observation).collect::<Vec<_>>(),
                                "rewards":results.iter().map(|r| r.reward).collect::<Vec<_>>(),
                                "terminals":results.iter().map(|r| r.terminal).collect::<Vec<_>>(),
                                "truncated":results.iter().map(|r| r.truncated).collect::<Vec<_>>(),
                                "executed_ticks":results.iter().map(|r| r.executed_ticks).collect::<Vec<_>>(),
                                "outcomes":outcomes}))
                        },
                        Operation::Scenario(source,seeds) => {
                            if seeds.is_empty() || seeds.len()>256 { return Err("scenario batch needs 1..256 seeds".into()); }
                            let value:Value=serde_json::from_str(&source).map_err(|e|e.to_string())?;
                            let observations:Vec<PublicObservation> = if value.is_array() {
                                serde_json::from_value(value).map_err(|e|e.to_string())?
                            } else { vec![serde_json::from_value(value).map_err(|e|e.to_string())?] };
                            if observations.len()!=1 && observations.len()!=seeds.len() {
                                return Err("provide one public observation or one per scenario seed".into());
                            }
                            let mut next=Vec::with_capacity(seeds.len());
                            for (index,seed) in seeds.into_iter().enumerate() {
                                next.push(ScenarioFactory::from_public(&observations[if observations.len()==1 {0}else{index}],seed)?);
                            }
                            simulations=next; checkpoints.clear(); Ok(Value::Null)
                        },
                        Operation::Checkpoint => {
                            let mut tokens=Vec::new();
                            for simulator in &mut simulations {
                                let token=next_checkpoint;
                                next_checkpoint=next_checkpoint.checked_add(1).ok_or("checkpoint token space exhausted")?;
                                checkpoints.insert(token,simulator.exact_checkpoint()); tokens.push(token);
                            }
                            Ok(json!(tokens))
                        },
                        Operation::Restore(tokens) => {
                            if tokens.len()!=simulations.len() { return Err("one checkpoint token is required per simulator".into()); }
                            if tokens.iter().any(|token|!checkpoints.contains_key(token)) { return Err("unknown checkpoint token".into()); }
                            for (simulator,token) in simulations.iter_mut().zip(tokens) { simulator.restore(&checkpoints[&token]); }
                            Ok(json!(simulations.iter_mut().map(Simulator::observe).collect::<Vec<_>>()))
                        },
                        Operation::Shutdown => unreachable!(),
                    }
                }));
                let result = result.unwrap_or_else(|panic| Err(panic.downcast_ref::<String>().cloned()
                    .or_else(||panic.downcast_ref::<&str>().map(|s|s.to_string())).unwrap_or_else(||"simulator panic".into())));
                let _=request.reply.send(result);
            }
        }).expect("start simulator owner thread");
        Self { sender }
    }
    fn request(&self, operation: Operation) -> Reply {
        let (reply, receiver) = mpsc::channel();
        self.sender
            .send(Request { operation, reply })
            .map_err(|_| "simulator worker stopped".to_owned())?;
        receiver
            .recv()
            .map_err(|_| "simulator worker stopped before replying".to_owned())?
    }
    fn serialized(&self, operation: Operation) -> Result<String, String> {
        serde_json::to_string(&self.request(operation)?).map_err(|e| e.to_string())
    }
}
impl Drop for SimBatch {
    fn drop(&mut self) {
        let (reply, _) = mpsc::channel();
        let _ = self.sender.send(Request {
            operation: Operation::Shutdown,
            reply,
        });
    }
}
#[pymethods]
impl SimBatch {
    #[new]
    fn new(py: Python<'_>, seeds: Vec<u64>) -> PyResult<Self> {
        py.detach(move || {
            let batch = Self::spawn();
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
    fn observe(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| self.serialized(Operation::Observe))
            .map_err(PyRuntimeError::new_err)
    }
    fn step(&self, py: Python<'_>, plans_json: String, n_ticks: u64) -> PyResult<String> {
        py.detach(|| self.serialized(Operation::Step(plans_json, vec![n_ticks])))
            .map_err(PyRuntimeError::new_err)
    }
    /// Advance each scenario by its own remaining budget, so upgrade boundaries
    /// cannot silently shorten one candidate's comparison horizon.
    fn step_each(&self, py: Python<'_>, plans_json: String, n_ticks: Vec<u64>) -> PyResult<String> {
        py.detach(|| self.serialized(Operation::Step(plans_json, n_ticks)))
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
            let batch = Self::spawn();
            batch
                .request(Operation::Scenario(observations_json, seeds))
                .map_err(PyRuntimeError::new_err)?;
            Ok(batch)
        })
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
#[pymodule]
fn minimetro_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<SimBatch>()?;
    module.add("API_VERSION", 1)?;
    Ok(())
}

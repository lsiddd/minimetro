//! Each owner creates, mutates and drops its Bevy worlds on one Rust thread.
use metro_sim::{
    application::agent::{
        ExactCheckpoint, PublicObservation, ScenarioFactory, Simulator, StepResult,
    },
    game::commands::{ActionPlan, CommandOutcome},
};
use std::{
    collections::HashMap,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc::{self, Sender},
    },
    thread::JoinHandle,
};
static NEXT_CHECKPOINT: AtomicU64 = AtomicU64::new(1);

#[derive(serde::Serialize)]
#[serde(untagged)]
pub enum BatchData {
    Observations(Vec<PublicObservation>),
    Steps(Vec<(usize, StepResult, CommandOutcome)>),
    Tokens(Vec<u64>),
    Empty,
}
pub type Reply = Result<BatchData, String>;
pub enum Operation {
    Reset(Vec<u64>),
    Observe,
    Step(Vec<(usize, ActionPlan, u64)>),
    Scenario(Vec<PublicObservation>, Vec<u64>),
    Checkpoint,
    Restore(Vec<u64>),
    Release(Vec<u64>),
    Shutdown,
}
struct Request {
    operation: Operation,
    reply: Sender<Reply>,
}

pub struct Owner {
    sender: Mutex<Option<Sender<Request>>>,
    owner: Mutex<Option<JoinHandle<()>>>,
}
impl Owner {
    pub fn spawn() -> Result<Self, String> {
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
                            Ok(BatchData::Observations(last_observations.iter().flatten().cloned().collect()))
                        },
                        Operation::Observe => {
                            for (simulator,observation) in simulations.iter_mut().zip(&mut last_observations) {
                                if observation.is_none() { *observation=Some(simulator.observe()); }
                            }
                            Ok(BatchData::Observations(last_observations.iter().flatten().cloned().collect()))
                        },
                        Operation::Step(entries) => {
                            if entries.iter().any(|(index, _, ticks)| *index >= simulations.len() || *ticks > 1_000_000) {
                                return Err("invalid active slot or tick budget".into());
                            }
                            let mut results = Vec::with_capacity(entries.len());
                            for (index, plan, ticks) in entries {
                                let simulator = &mut simulations[index];
                                let outcome = simulator.apply_plan(&plan);
                                let result = simulator.advance_ticks(ticks);
                                last_observations[index] = Some(result.observation.clone());
                                results.push((index, result, outcome));
                            }
                            Ok(BatchData::Steps(results))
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
                            simulations=next; last_observations=vec![None;simulations.len()]; checkpoints.clear(); Ok(BatchData::Empty)
                        },
                        Operation::Release(tokens) => {
                            if tokens.iter().any(|token| !checkpoints.contains_key(token)) {
                                return Err("unknown checkpoint token".into());
                            }
                            for token in tokens { checkpoints.remove(&token); }
                            Ok(BatchData::Empty)
                        },
                        Operation::Checkpoint => {
                            if checkpoints.len() + simulations.len() > simulations.len() * 64 {
                                return Err("checkpoint capacity reached; release unused checkpoints".into());
                            }
                            last_observations.fill(None);
                            let mut tokens=Vec::new();
                            for simulator in &mut simulations {
                                let token=NEXT_CHECKPOINT.fetch_update(Ordering::Relaxed, Ordering::Relaxed,
                                    |value|value.checked_add(1)).map_err(|_|"checkpoint token space exhausted")?;
                                checkpoints.insert(token,simulator.exact_checkpoint()); tokens.push(token);
                            }
                            Ok(BatchData::Tokens(tokens))
                        },
                        Operation::Restore(tokens) => {
                            if tokens.len()!=simulations.len() { return Err("one checkpoint token is required per simulator".into()); }
                            if tokens.iter().any(|token|!checkpoints.contains_key(token)) { return Err("unknown checkpoint token".into()); }
                            for (simulator,token) in simulations.iter_mut().zip(tokens) { simulator.restore(&checkpoints[&token]); }
                            last_observations = simulations.iter_mut().map(|simulator|Some(simulator.observe())).collect();
                            Ok(BatchData::Observations(last_observations.iter().flatten().cloned().collect()))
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
    pub fn enqueue(&self, operation: Operation) -> Result<mpsc::Receiver<Reply>, String> {
        let (reply, receiver) = mpsc::channel();
        self.sender
            .lock()
            .map_err(|_| "simulator owner lock poisoned")?
            .as_ref()
            .ok_or("simulator batch is closed")?
            .send(Request { operation, reply })
            .map_err(|_| "simulator worker stopped")?;
        Ok(receiver)
    }
    pub fn shutdown(&self) {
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
impl Drop for Owner {
    fn drop(&mut self) {
        self.shutdown();
    }
}

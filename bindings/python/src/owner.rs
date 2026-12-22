//! Each owner creates, mutates and drops its Bevy worlds on one Rust thread.
use metro_sim::{
    application::agent::{
        CriticRow, ExactCheckpoint, PublicObservation, ScenarioFactory, Simulator, StepResult,
    },
    game::{
        commands::{ActionPlan, CommandOutcome},
        maps::CityMap,
        modes::GameMode,
    },
};
use std::{
    cell::RefCell,
    collections::HashMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc::{self, Receiver, Sender},
    },
    thread::JoinHandle,
};
static NEXT_CHECKPOINT: AtomicU64 = AtomicU64::new(1);

pub enum BatchData {
    Observations(Vec<PublicObservation>),
    Potentials(Vec<f64>),
    Critic(Vec<Vec<CriticRow>>),
    Steps(Vec<(usize, StepResult, CommandOutcome)>, Vec<f64>),
    Tokens(Vec<u64>),
    TrainingRoot(Arc<ExactCheckpoint>),
    InvalidScenario(String),
    Empty,
}
pub type Reply = Result<BatchData, String>;
pub enum Operation {
    Reset(Vec<u64>, CityMap),
    Observe(bool),
    TrainingPotentials,
    TrainingEntities,
    Step {
        entries: Vec<(usize, ActionPlan, u64)>,
        controls: bool,
        events: bool,
        potentials: bool,
    },
    TrainingRoot(Option<usize>),
    ForkTraining(Arc<ExactCheckpoint>, Vec<u64>),
    ForkPublic(Arc<PublicObservation>, Vec<u64>),
    Clear,
    StageScenario(Vec<PublicObservation>, Vec<u64>),
    FinishScenario {
        commit: bool,
    },
    Checkpoint,
    Restore(Vec<u64>),
    Release(Vec<u64>),
}
struct Slot {
    simulator: Simulator,
    observation: Option<PublicObservation>,
}

impl Slot {
    fn new(simulator: Simulator) -> Self {
        Self {
            simulator,
            observation: None,
        }
    }

    fn observe(&mut self) -> PublicObservation {
        self.observation
            .get_or_insert_with(|| self.simulator.observe())
            .clone()
    }
}

#[derive(Default)]
struct Partition {
    slots: Vec<Slot>,
    staged: Option<Vec<Slot>>,
    checkpoints: HashMap<u64, ExactCheckpoint>,
}

impl Partition {
    fn observations(&mut self) -> BatchData {
        BatchData::Observations(self.slots.iter_mut().map(Slot::observe).collect())
    }

    fn potentials(&mut self) -> Vec<f64> {
        self.slots
            .iter_mut()
            .map(|slot| slot.simulator.training_potential())
            .collect()
    }

    fn execute(&mut self, operation: Operation) -> Reply {
        match operation {
            Operation::Reset(seeds, city) => {
                self.slots = seeds
                    .into_iter()
                    .map(|seed| Simulator::with_map_mode(seed, city, GameMode::Normal))
                    .map(Slot::new)
                    .collect();
                self.checkpoints.clear();
                Ok(self.observations())
            }
            Operation::TrainingEntities => Ok(BatchData::Critic(
                self.slots
                    .iter_mut()
                    .map(|slot| slot.simulator.training_entities())
                    .collect(),
            )),
            Operation::TrainingPotentials => Ok(BatchData::Potentials(self.potentials())),
            Operation::TrainingRoot(None) => Ok(BatchData::Empty),
            Operation::TrainingRoot(Some(index)) => Ok(BatchData::TrainingRoot(Arc::new(
                self.slots[index].simulator.exact_checkpoint(),
            ))),
            Operation::ForkTraining(root, seeds) => {
                self.slots = seeds
                    .into_iter()
                    .map(|seed| Slot::new(Simulator::fork_training(&root, seed)))
                    .collect();
                Ok(BatchData::Empty)
            }
            Operation::ForkPublic(root, seeds) => {
                for seed in seeds {
                    self.slots
                        .push(Slot::new(ScenarioFactory::from_public(&root, seed)?));
                }
                Ok(BatchData::Empty)
            }
            Operation::Clear => {
                self.slots.clear();
                self.checkpoints.clear();
                self.staged = None;
                Ok(BatchData::Empty)
            }
            Operation::Observe(false) => Ok(self.observations()),
            Operation::Observe(true) => Ok(BatchData::Observations(
                self.slots
                    .iter_mut()
                    .map(|slot| {
                        let mut row = slot.observe();
                        slot.simulator.add_controls(&mut row);
                        row
                    })
                    .collect(),
            )),
            Operation::Step {
                entries,
                controls,
                events,
                potentials,
            } => {
                let mut results = Vec::with_capacity(entries.len());
                for (index, plan, ticks) in entries {
                    let slot = &mut self.slots[index];
                    let outcome = slot.simulator.apply_plan(&plan);
                    let mut result = if events
                        && (!controls
                            || metro_sim::application::agent::simulator::interruptible(&plan))
                    {
                        slot.simulator.advance_until_event(ticks)
                    } else {
                        slot.simulator.advance_ticks(ticks)
                    };
                    // Stepping already returns the snapshot. Rebuild the plain view
                    // lazily only if the caller explicitly observes this slot again.
                    slot.observation = None;
                    if controls {
                        slot.simulator.add_controls(&mut result.observation);
                    }
                    results.push((index, result, outcome));
                }
                let feedback = if potentials {
                    self.potentials()
                } else {
                    Vec::new()
                };
                Ok(BatchData::Steps(results, feedback))
            }
            Operation::StageScenario(observations, seeds) => {
                let slots = seeds
                    .into_iter()
                    .zip(observations.iter().cycle())
                    .map(|(seed, observation)| {
                        ScenarioFactory::from_public(observation, seed).map(Slot::new)
                    })
                    .collect::<Result<_, _>>();
                match slots {
                    Ok(slots) => {
                        self.staged = Some(slots);
                        Ok(BatchData::Empty)
                    }
                    Err(error) => Ok(BatchData::InvalidScenario(error)),
                }
            }
            Operation::FinishScenario { commit } => {
                let staged = self.staged.take();
                if commit {
                    self.slots = staged.ok_or("scenario partition was not staged")?;
                    self.checkpoints.clear();
                }
                Ok(BatchData::Empty)
            }
            Operation::Release(tokens) => {
                for token in tokens {
                    self.checkpoints.remove(&token);
                }
                Ok(BatchData::Empty)
            }
            Operation::Checkpoint => {
                let mut tokens = Vec::with_capacity(self.slots.len());
                for slot in &mut self.slots {
                    let token = NEXT_CHECKPOINT
                        .try_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
                            value.checked_add(1)
                        })
                        .map_err(|_| "checkpoint token space exhausted")?;
                    self.checkpoints
                        .insert(token, slot.simulator.exact_checkpoint());
                    slot.observation = None;
                    tokens.push(token);
                }
                Ok(BatchData::Tokens(tokens))
            }
            Operation::Restore(tokens) => {
                for (slot, token) in self.slots.iter_mut().zip(tokens) {
                    slot.simulator.restore(&self.checkpoints[&token]);
                    slot.observation = None;
                }
                Ok(self.observations())
            }
        }
    }
}

fn serve(receiver: Receiver<Operation>, replies: Sender<Reply>) {
    let mut partition = Partition::default();
    for operation in receiver {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            partition.execute(operation)
        }));
        match result {
            Ok(reply) => {
                if replies.send(reply).is_err() {
                    break;
                }
            }
            Err(panic) => {
                let message = panic
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_else(|| "simulator panic".into());
                let _ = replies.send(Err(message));
                // A panic may have interrupted a world mutation.
                break;
            }
        }
    }
}

// A search actor runs several rounds with different batch widths. Reuse its
// threads and thread-local geometry caches only after every world is dropped.
const MAX_IDLE: usize = 8;
thread_local! {
    static IDLE: RefCell<Vec<Worker>> = const { RefCell::new(Vec::new()) };
}

struct Worker {
    sender: Sender<Operation>,
    replies: Receiver<Reply>,
    thread: JoinHandle<()>,
    pid: u32,
}

impl Worker {
    fn spawn() -> Result<Self, String> {
        let (sender, receiver) = mpsc::channel();
        let (reply, replies) = mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("minimetro-sim-owner".into())
            .spawn(move || serve(receiver, reply))
            .map_err(|error| format!("start simulator owner thread: {error}"))?;
        Ok(Self {
            sender,
            replies,
            thread,
            pid: std::process::id(),
        })
    }
}

pub struct Owner(Mutex<Option<Worker>>);

impl Owner {
    pub fn spawn(public_fork: bool) -> Result<Self, String> {
        if public_fork
            && let Some(worker) = IDLE.with_borrow_mut(Vec::pop)
            && worker.pid == std::process::id()
        {
            return Ok(Self(Mutex::new(Some(worker))));
        }
        Ok(Self(Mutex::new(Some(Worker::spawn()?))))
    }
    pub fn enqueue(&self, operation: Operation) -> Result<&Self, String> {
        self.0
            .lock()
            .map_err(|_| "simulator owner lock poisoned")?
            .as_ref()
            .ok_or("simulator batch is closed")?
            .sender
            .send(operation)
            .map_err(|_| "simulator worker stopped")?;
        Ok(self)
    }
    pub fn receive(&self) -> Reply {
        self.0
            .lock()
            .map_err(|_| "simulator reply lock poisoned")?
            .as_ref()
            .ok_or("simulator batch is closed")?
            .replies
            .recv()
            .map_err(|_| "simulator owner stopped")?
    }
    fn take(&self) -> Option<Worker> {
        self.0
            .lock()
            .unwrap_or_else(|lock| lock.into_inner())
            .take()
    }
    pub fn park_all(owners: &[Self]) {
        IDLE.with_borrow_mut(|idle| {
            let remaining = MAX_IDLE - idle.len();
            idle.extend(owners.iter().take(remaining).filter_map(Self::take));
        });
    }
    pub fn shutdown_all(owners: &[Self]) {
        // Disconnect all partitions before waiting on any one thread.
        let threads: Vec<_> = owners
            .iter()
            .filter_map(Self::take)
            .map(|worker| worker.thread)
            .collect();
        for thread in threads {
            let _ = thread.join();
        }
    }
}
impl Drop for Owner {
    fn drop(&mut self) {
        if let Some(worker) = self.take() {
            drop(worker.sender);
            let _ = worker.thread.join();
        }
    }
}

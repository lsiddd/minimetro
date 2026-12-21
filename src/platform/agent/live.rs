use crate::{
    application::{
        agent::{
            PublicObservation, observe_world,
            operations::add_controls,
            simulator::{DecisionWindow, PauseBudget},
        },
        agent_runtime::{AgentApplySet, AgentStatus},
        session::{SessionActionsSet, SessionReset},
    },
    game::{
        commands::{ActionPlan, apply_plan},
        schedule::GameSet,
        state::{GameState, simulation_running},
    },
};
use bevy::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
    collections::VecDeque,
    io::{Read, Write},
    path::PathBuf,
    sync::{Mutex, mpsc},
    time::{Duration, Instant},
};

const MAX_FRAME: usize = 8 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct AgentConfig {
    pub socket: PathBuf,
    pub budget: Duration,
    pub observation_period: Duration,
    pub decision_seconds: f32,
}

impl AgentConfig {
    pub fn at(socket: impl Into<PathBuf>) -> Self {
        Self {
            socket: socket.into(),
            budget: Duration::from_millis(200),
            observation_period: Duration::from_millis(100),
            decision_seconds: 1.,
        }
    }
}

#[derive(Serialize)]
struct Request {
    protocol_version: u32,
    session_epoch: u64,
    request_id: u64,
    observation_tick: u64,
    structural_revision: u64,
    budget_ms: u64,
    previous_plan: ActionPlan,
    #[serde(skip_serializing_if = "Option::is_none")]
    previous_outcome: Option<PreviousOutcome>,
    observation: PublicObservation,
    history: Vec<PublicObservation>,
}

#[derive(Default, Deserialize)]
struct Diagnostics {
    advance_ticks: Option<u64>,
}

#[derive(Deserialize)]
struct Response {
    #[serde(default)]
    diagnostics: Diagnostics,
    protocol_version: u32,
    session_epoch: u64,
    request_id: u64,
    observation_tick: u64,
    structural_revision: u64,
    plan: ActionPlan,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum PreviousOutcome {
    Accepted,
    Rejected,
    Discarded,
}

struct TransportResult {
    session_epoch: u64,
    request_id: u64,
    result: Result<Response, String>,
}

struct Pending {
    request_id: u64,
    tick: u64,
    revision: u64,
    sent: Instant,
}

#[derive(Default)]
struct PolicyClock {
    timed: bool,
    paused: bool,
    budget: PauseBudget,
    advance: Option<(u64, DecisionWindow)>,
}

impl PolicyClock {
    fn release(&mut self, time: &mut Time<Virtual>) {
        if self.paused {
            time.unpause();
            self.paused = false;
        }
    }
}

#[derive(Resource)]
struct Runtime {
    clock: PolicyClock,
    config: AgentConfig,
    requests: mpsc::SyncSender<Request>,
    responses: Mutex<mpsc::Receiver<TransportResult>>,
    pending: Option<Pending>,
    history: VecDeque<PublicObservation>,
    next_request: u64,
    epoch: u64,
    tick: u64,
    last_observation: Option<Instant>,
    next_heartbeat: Option<u64>,
    last_request: Option<PublicObservation>,
    previous_outcome: Option<PreviousOutcome>,
    previous_plan: ActionPlan,
    last_enabled: bool,
}

pub struct AgentPlugin(pub AgentConfig);

impl Plugin for AgentPlugin {
    fn build(&self, app: &mut App) {
        let (request_tx, request_rx) = mpsc::sync_channel(1);
        let (response_tx, response_rx) = mpsc::sync_channel(1);
        let config = self.0.clone();
        let socket = config.socket.clone();
        std::thread::Builder::new()
            .name("minimetro-agent-io".into())
            .spawn(move || transport(socket, request_rx, response_tx))
            .expect("create agent transport thread");
        app.insert_resource(Runtime {
            clock: PolicyClock::default(),
            config,
            requests: request_tx,
            responses: Mutex::new(response_rx),
            pending: None,
            history: VecDeque::new(),
            next_request: 0,
            epoch: 0,
            tick: 0,
            last_observation: None,
            next_heartbeat: None,
            last_request: None,
            previous_outcome: None,
            previous_plan: wait_plan(),
            last_enabled: true,
        })
        .insert_resource(AgentStatus {
            available: true,
            enabled: true,
            message: "A alterna o controle · somente observações públicas".into(),
            ..default()
        })
        .add_observer(reset)
        .add_systems(FixedFirst, count_tick.run_if(simulation_running))
        .add_systems(
            FixedLast,
            wake_on_event.run_if(|r: Res<Runtime>| r.clock.advance.is_some()),
        )
        .add_systems(
            Update,
            receive
                .in_set(AgentApplySet)
                .after(SessionActionsSet)
                .before(GameSet::FleetCommands)
                .before(GameSet::EditingCommands)
                .before(GameSet::Transfers),
        )
        .add_systems(Last, send_observation);
    }
}

fn reset(_: On<SessionReset>, mut runtime: ResMut<Runtime>, mut time: ResMut<Time<Virtual>>) {
    runtime.clock.release(&mut time);
    runtime.clock = PolicyClock::default();
    runtime.epoch = runtime.epoch.wrapping_add(1);
    runtime.tick = 0;
    runtime.pending = None;
    runtime.history.clear();
    runtime.last_observation = None;
    runtime.next_heartbeat = None;
    runtime.previous_outcome = None;
    runtime.last_request = None;
    runtime.previous_plan = wait_plan();
}

fn wait_plan() -> ActionPlan {
    ActionPlan {
        actions: vec![crate::game::commands::GameCommand::Wait],
    }
}

fn count_tick(mut runtime: ResMut<Runtime>) {
    runtime.tick += 1;
}

fn wake_on_event(world: &mut World) {
    world.resource_scope(|world, mut runtime: Mut<Runtime>| {
        let tick = runtime.tick;
        if let Some((until, window)) = &mut runtime.clock.advance
            && (tick >= *until
                || window.interrupted(world)
                || world
                    .resource::<crate::game::progression::WeeklyProgress>()
                    .offers
                    .is_some())
        {
            runtime.clock.advance = None;
            // Do not cross another fixed tick on a slow frame or during fast playback.
            let mut fixed = world.resource_mut::<Time<Fixed>>();
            let overstep = fixed.overstep();
            fixed.discard_overstep(overstep);
        }
    });
}

fn receive(world: &mut World) {
    world.resource_scope(|world, mut runtime: Mut<Runtime>| {
        let enabled = world.resource::<AgentStatus>().enabled;
        if enabled != runtime.last_enabled {
            runtime
                .clock
                .release(&mut world.resource_mut::<Time<Virtual>>());
            runtime.clock = PolicyClock::default();
            runtime.last_enabled = enabled;
            runtime.epoch = runtime.epoch.wrapping_add(1);
            runtime.pending = None;
            runtime.history.clear();
            runtime.last_observation = None;
            runtime.next_heartbeat = None;
            runtime.previous_outcome = None;
            runtime.last_request = None;
            runtime.previous_plan = wait_plan();
        }
        let response = runtime.responses.lock().unwrap().try_recv();
        if let Ok(response) = response
            && response.session_epoch == runtime.epoch
            && runtime
                .pending
                .as_ref()
                .is_some_and(|pending| pending.request_id == response.request_id)
        {
            runtime
                .clock
                .release(&mut world.resource_mut::<Time<Virtual>>());
            match response.result {
                Err(error) => {
                    runtime.pending = None;
                    runtime.previous_outcome = Some(PreviousOutcome::Discarded);
                    let mut status = world.resource_mut::<AgentStatus>();
                    runtime.clock = PolicyClock::default();
                    status.connected = false;
                    status.message = error;
                }
                Ok(response) => {
                    let Some(pending) = runtime.pending.as_ref() else {
                        return;
                    };
                    if response.request_id != pending.request_id
                        || response.session_epoch != runtime.epoch
                    {
                        return;
                    }
                    let elapsed = pending.sent.elapsed();
                    let observation = observe_world(world, runtime.tick);
                    let reason = if response.protocol_version != 1 {
                        Some("versão de protocolo incompatível")
                    } else if !world.resource::<AgentStatus>().enabled {
                        Some("controle desligado")
                    } else if elapsed > runtime.config.budget {
                        Some("resposta fora do prazo")
                    } else if response.observation_tick != pending.tick
                        || response.structural_revision != pending.revision
                    {
                        Some("resposta pertence a outra observação")
                    } else if !runtime
                        .last_request
                        .as_ref()
                        .is_some_and(|source| source.structure_compatible(&observation))
                    {
                        runtime.last_request = None;
                        Some("a cidade mudou durante a decisão")
                    } else {
                        None
                    };
                    let ticks = response.diagnostics.advance_ticks;
                    let stale = ticks.is_some() && response.observation_tick != runtime.tick;
                    let budget = ticks.and_then(|n| {
                        runtime.clock.budget.next(
                            &response.plan,
                            n,
                            !observation.upgrade_offers.is_empty(),
                        )
                    });
                    runtime.pending = None;
                    runtime.clock.timed = ticks.is_some();
                    // The first response negotiates timing. Re-request if playback has moved.
                    let reason = reason.or(if stale {
                        Some("relógio avançou durante a decisão")
                    } else if ticks.is_some() && budget.is_none() {
                        Some("ação fora do orçamento de pausa")
                    } else {
                        None
                    });
                    if let Some(reason) = reason {
                        runtime.previous_outcome = Some(PreviousOutcome::Discarded);
                        let mut status = world.resource_mut::<AgentStatus>();
                        status.rejected += 1;
                        status.message = reason.into();
                        return;
                    }
                    let outcome = apply_plan(world, &response.plan);
                    if let (Some(n), Some(next)) = (ticks, budget) {
                        runtime.clock.budget = if outcome.accepted {
                            next
                        } else {
                            PauseBudget::refused()
                        };
                        if n > 0 {
                            runtime.clock.advance =
                                Some((runtime.tick.saturating_add(n), DecisionWindow::new(world)));
                        }
                    }
                    let mut status = world.resource_mut::<AgentStatus>();
                    status.connected = true;
                    status.latency_ms = elapsed.as_secs_f64() * 1000.;
                    if outcome.accepted {
                        runtime.previous_plan = response.plan;
                        runtime.previous_outcome = Some(PreviousOutcome::Accepted);
                        status.decisions += 1;
                        status.message = format!(
                            "{} ações aceitas · A assume/libera o controle",
                            outcome.applied
                        );
                    } else {
                        runtime.previous_outcome = Some(PreviousOutcome::Rejected);
                        status.rejected += 1;
                        status.message = outcome.reason.unwrap_or_else(|| "plano recusado".into());
                    }
                }
            }
        }
        if runtime
            .pending
            .as_ref()
            .is_some_and(|p| p.sent.elapsed() > runtime.config.budget)
        {
            runtime
                .clock
                .release(&mut world.resource_mut::<Time<Virtual>>());
            runtime.clock = PolicyClock::default();
            runtime.pending = None;
            runtime.previous_outcome = Some(PreviousOutcome::Discarded);
            let mut status = world.resource_mut::<AgentStatus>();
            status.timeouts += 1;
            status.message = "Prazo excedido; mantendo a rede atual".into();
        }
    });
}

fn send_observation(world: &mut World) {
    let state = *world.resource::<State<GameState>>().get();
    if !matches!(state, GameState::Playing | GameState::Upgrade) {
        return;
    }
    world.resource_scope(|world, mut runtime: Mut<Runtime>| {
        if !world.resource::<AgentStatus>().enabled {
            return;
        }
        if state == GameState::Upgrade && crate::application::session::acknowledge_locomotive(world)
        {
            return;
        }
        if runtime.clock.timed && (runtime.pending.is_some() || runtime.clock.advance.is_some()) {
            return;
        }
        let now = Instant::now();
        let sensor_due = runtime
            .last_observation
            .is_none_or(|last| now.duration_since(last) >= runtime.config.observation_period);
        let due = runtime.clock.timed
            || runtime
                .next_heartbeat
                .is_none_or(|next| runtime.tick >= next);
        if !(sensor_due || (due && runtime.pending.is_none())) {
            return;
        }
        let observation = observe_world(world, runtime.tick);
        if sensor_due {
            runtime.last_observation = Some(now);
            runtime.history.push_back(observation.clone());
            while runtime.history.len() > 32 {
                runtime.history.pop_front();
            }
        }
        let changed = !runtime
            .last_request
            .as_ref()
            .is_some_and(|source| source.structure_compatible(&observation));
        if runtime.pending.is_some() || (!changed && !due && observation.upgrade_offers.is_empty())
        {
            return;
        }
        let request_id = runtime.next_request;
        runtime.next_request += 1;
        let mut request = Request {
            protocol_version: 1,
            session_epoch: runtime.epoch,
            request_id,
            observation_tick: observation.tick,
            structural_revision: observation.revision,
            budget_ms: runtime.config.budget.as_millis().min(u128::from(u64::MAX)) as u64,
            previous_plan: runtime.previous_plan.clone(),
            previous_outcome: runtime.previous_outcome,
            observation: observation.clone(),
            history: runtime.history.iter().cloned().collect(),
        };
        add_controls(world, &mut request.observation);
        if runtime.requests.try_send(request).is_ok() {
            if runtime.clock.timed {
                let mut time = world.resource_mut::<Time<Virtual>>();
                if !time.is_paused() {
                    time.pause();
                    runtime.clock.paused = true;
                }
            }
            runtime.pending = Some(Pending {
                request_id,
                tick: observation.tick,
                revision: observation.revision,
                sent: now,
            });
            if due && !runtime.clock.timed {
                // Structural wakeups do not shift the normal decision grid.
                let period = ((runtime.config.decision_seconds * 60.).round() as u64).max(1);
                let anchor = runtime.next_heartbeat.unwrap_or(observation.tick);
                let remaining = period - (observation.tick - anchor) % period;
                runtime.next_heartbeat = Some(observation.tick.saturating_add(remaining));
            }
            runtime.last_request = Some(observation);
            runtime.previous_outcome = None;
            runtime.history.clear();
            runtime.previous_plan = wait_plan();
        }
    });
}

#[cfg(unix)]
fn transport(
    socket: PathBuf,
    requests: mpsc::Receiver<Request>,
    responses: mpsc::SyncSender<TransportResult>,
) {
    use std::os::unix::net::UnixStream;
    let mut connection = None;
    for request in requests {
        let result = (|| -> Result<Response, String> {
            if connection.is_none() {
                connection = Some(
                    UnixStream::connect(&socket)
                        .map_err(|e| format!("Agente indisponível: {e}"))?,
                );
            }
            let stream = connection.as_mut().unwrap();
            let timeout = Duration::from_millis(request.budget_ms.max(1));
            stream
                .set_read_timeout(Some(timeout))
                .map_err(|e| e.to_string())?;
            stream
                .set_write_timeout(Some(timeout))
                .map_err(|e| e.to_string())?;
            write_frame(
                stream,
                &serde_json::to_vec(&request).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
            let bytes = read_frame(stream).map_err(|e| e.to_string())?;
            serde_json::from_slice(&bytes).map_err(|e| format!("Resposta inválida do agente: {e}"))
        })();
        if result.is_err() {
            connection = None;
        }
        if responses
            .send(TransportResult {
                session_epoch: request.session_epoch,
                request_id: request.request_id,
                result,
            })
            .is_err()
        {
            return;
        }
    }
}

#[cfg(not(unix))]
fn transport(
    _: PathBuf,
    requests: mpsc::Receiver<Request>,
    responses: mpsc::SyncSender<TransportResult>,
) {
    for request in requests {
        if responses
            .send(TransportResult {
                session_epoch: request.session_epoch,
                request_id: request.request_id,
                result: Err("O transporte local requer Unix nesta versão".into()),
            })
            .is_err()
        {
            return;
        }
    }
}

fn write_frame(stream: &mut impl Write, bytes: &[u8]) -> std::io::Result<()> {
    if bytes.len() > MAX_FRAME {
        return Err(std::io::Error::other("agent frame exceeds limit"));
    }
    stream.write_all(&(bytes.len() as u32).to_be_bytes())?;
    stream.write_all(bytes)
}

fn read_frame(stream: &mut impl Read) -> std::io::Result<Vec<u8>> {
    let mut length = [0; 4];
    stream.read_exact(&mut length)?;
    let length = u32::from_be_bytes(length) as usize;
    if length > MAX_FRAME {
        return Err(std::io::Error::other("agent frame exceeds limit"));
    }
    let mut bytes = vec![0; length];
    stream.read_exact(&mut bytes)?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        application::session::SessionAction,
        game::{
            commands::GameCommand,
            network::Network,
            passengers::{Onboard, Passenger, PassengerStats, StationQueue},
            simulation::Train,
            state::GameClock,
            stations::Shape,
            terrain::Terrain,
        },
    };
    use bevy::time::TimeUpdateStrategy;

    fn fixture() -> (
        App,
        mpsc::Receiver<Request>,
        mpsc::SyncSender<TransportResult>,
    ) {
        let mut app = crate::build_seeded_headless_app(42);
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO));
        app.update();
        app.world_mut().write_message(SessionAction::NewGame);
        app.update();
        app.update();
        app.insert_resource(Terrain::default());
        let (request_tx, request_rx) = mpsc::sync_channel(1);
        let (response_tx, response_rx) = mpsc::sync_channel(1);
        let mut config = AgentConfig::at("/unused-test-agent.sock");
        config.budget = Duration::from_secs(60);
        config.observation_period = Duration::ZERO;
        app.insert_resource(Runtime {
            clock: PolicyClock::default(),
            config,
            requests: request_tx,
            responses: Mutex::new(response_rx),
            pending: None,
            history: VecDeque::new(),
            next_request: 0,
            epoch: 3,
            tick: 0,
            last_observation: None,
            next_heartbeat: None,
            last_request: None,
            previous_outcome: None,
            previous_plan: wait_plan(),
            last_enabled: true,
        })
        .insert_resource(AgentStatus {
            available: true,
            enabled: true,
            ..default()
        })
        .add_observer(reset)
        .add_systems(FixedFirst, count_tick.run_if(simulation_running))
        .add_systems(
            FixedLast,
            wake_on_event.run_if(|r: Res<Runtime>| r.clock.advance.is_some()),
        )
        .add_systems(Update, receive)
        .add_systems(Last, send_observation);
        (app, request_rx, response_tx)
    }

    #[test]
    fn live_agent_acknowledges_the_receipt_before_requesting_a_choice() {
        use crate::game::progression::{Upgrade, WeeklyProgress};
        let (mut app, requests, _) = fixture();
        app.insert_resource(State::new(GameState::Upgrade));
        let mut weekly = app.world_mut().resource_mut::<WeeklyProgress>();
        weekly.offers = Some([Upgrade::Tunnels, Upgrade::Carriage]);
        weekly.locomotive_pending = true;
        app.world_mut().resource_mut::<AgentStatus>().enabled = false;
        send_observation(app.world_mut());
        assert!(app.world().resource::<WeeklyProgress>().locomotive_pending);
        app.world_mut().resource_mut::<AgentStatus>().enabled = true;
        send_observation(app.world_mut());
        assert!(requests.try_recv().is_err());
        send_observation(app.world_mut());
        let request = requests.try_recv().unwrap();
        assert_eq!(request.observation.upgrade_offers, ["Tunnels", "Carriage"]);
    }

    fn arm(app: &mut App, sent: Instant) -> Response {
        let observation = observe_world(app.world_mut(), 80);
        let mut runtime = app.world_mut().resource_mut::<Runtime>();
        runtime.tick = 80;
        runtime.last_request = Some(observation.clone());
        runtime.pending = Some(Pending {
            request_id: 12,
            tick: 80,
            revision: observation.revision,
            sent,
        });
        Response {
            diagnostics: Diagnostics::default(),
            protocol_version: 1,
            session_epoch: runtime.epoch,
            request_id: 12,
            observation_tick: 80,
            structural_revision: observation.revision,
            plan: ActionPlan {
                actions: vec![GameCommand::Wait],
            },
        }
    }

    fn deliver(tx: &mpsc::SyncSender<TransportResult>, response: Response) {
        tx.try_send(TransportResult {
            session_epoch: response.session_epoch,
            request_id: response.request_id,
            result: Ok(response),
        })
        .unwrap_or_else(|_| panic!("test response channel is available"));
    }

    #[test]
    fn timed_policy_pauses_between_edits_and_releases_on_advance_or_disconnect() {
        let (mut app, requests, tx) = fixture();
        let mut response = arm(&mut app, Instant::now());
        let view = observe_world(app.world_mut(), 80);
        response.diagnostics.advance_ticks = Some(0);
        response.plan.actions = vec![GameCommand::SetLine {
            line: 0,
            stops: view.stations.iter().take(2).map(|s| s.id).collect(),
            closed: false,
        }];
        deliver(&tx, response);
        app.update();
        let request = requests.try_recv().unwrap();
        assert_eq!(request.observation_tick, 80);
        assert_eq!(request.previous_outcome, Some(PreviousOutcome::Accepted));
        assert_eq!(request.observation.lines[0].room, Some(true));
        assert!(app.world().resource::<Time<Virtual>>().is_paused());
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
            100,
        )));
        app.update();
        assert_eq!(app.world().resource::<Runtime>().tick, 80);
        deliver(
            &tx,
            Response {
                diagnostics: Diagnostics {
                    advance_ticks: Some(25),
                },
                protocol_version: 1,
                session_epoch: request.session_epoch,
                request_id: request.request_id,
                observation_tick: request.observation_tick,
                structural_revision: request.structural_revision,
                plan: wait_plan(),
            },
        );
        app.update();
        assert!(!app.world().resource::<Time<Virtual>>().is_paused());
        for _ in 0..5 {
            app.update();
        }
        let next = requests.try_recv().unwrap();
        assert_eq!(next.observation_tick, 105);
        assert!(next.observation.trains[0].service.is_some());
        assert!(app.world().resource::<Time<Virtual>>().is_paused());
        app.world_mut().resource_mut::<AgentStatus>().enabled = false;
        app.update();
        assert!(!app.world().resource::<Time<Virtual>>().is_paused());
    }

    #[test]
    fn framed_transport_handles_partial_io_and_bounds_allocations() {
        let mut bytes = Vec::new();
        write_frame(&mut bytes, br#"{"ok":true}"#).unwrap();
        assert_eq!(
            read_frame(&mut bytes.as_slice()).unwrap(),
            br#"{"ok":true}"#
        );
        assert!(read_frame(&mut ((MAX_FRAME + 1) as u32).to_be_bytes().as_slice()).is_err());
        assert!(read_frame(&mut [0, 0, 0, 3, 1].as_slice()).is_err());
    }

    #[test]
    fn valid_response_applies_a_plan_without_advancing_the_city() {
        let (mut app, requests, responses) = fixture();
        let mut response = arm(&mut app, Instant::now());
        let observation = observe_world(app.world_mut(), 80);
        response.plan = ActionPlan {
            actions: vec![GameCommand::SetLine {
                line: 0,
                stops: observation.stations.iter().take(2).map(|s| s.id).collect(),
                closed: false,
            }],
        };
        let accepted_plan = response.plan.clone();
        let elapsed = app.world().resource::<GameClock>().elapsed;
        deliver(&responses, response);
        receive(app.world_mut());
        assert_eq!(app.world().resource::<Network>().lines[0].stops.len(), 2);
        assert_eq!(app.world().resource::<AgentStatus>().decisions, 1);
        assert!(app.world().resource::<AgentStatus>().connected);
        assert!(app.world().resource::<Runtime>().pending.is_none());
        assert_eq!(app.world().resource::<GameClock>().elapsed, elapsed);
        assert_eq!(
            app.world().resource::<Runtime>().previous_plan,
            accepted_plan
        );
        send_observation(app.world_mut());
        let next = requests.try_recv().unwrap();
        assert_eq!(next.previous_outcome, Some(PreviousOutcome::Accepted));
        assert_eq!(next.previous_plan, accepted_plan);
        assert_eq!(app.world().resource::<Runtime>().previous_plan, wait_plan());
    }

    #[test]
    fn expired_response_is_rejected_using_an_injected_old_instant() {
        let (mut app, _requests, responses) = fixture();
        let response = arm(&mut app, Instant::now() - Duration::from_secs(61));
        deliver(&responses, response);
        receive(app.world_mut());
        let status = app.world().resource::<AgentStatus>();
        assert_eq!(status.decisions, 0);
        assert_eq!(status.rejected, 1);
        assert!(status.message.contains("fora do prazo"));
        assert!(app.world().resource::<Runtime>().pending.is_none());
        assert_eq!(app.world().resource::<Runtime>().previous_plan, wait_plan());
        assert_eq!(
            app.world().resource::<Runtime>().previous_outcome,
            Some(PreviousOutcome::Discarded)
        );
    }

    #[test]
    fn a_silent_worker_times_out_without_waiting_in_the_frame() {
        let (mut app, _requests, _responses) = fixture();
        arm(&mut app, Instant::now() - Duration::from_secs(61));
        receive(app.world_mut());
        assert_eq!(app.world().resource::<AgentStatus>().timeouts, 1);
        assert!(app.world().resource::<Runtime>().pending.is_none());
    }

    #[test]
    fn response_to_an_edited_network_is_rejected() {
        let (mut app, _requests, responses) = fixture();
        let response = arm(&mut app, Instant::now());
        let observation = observe_world(app.world_mut(), 80);
        assert!(
            apply_plan(
                app.world_mut(),
                &ActionPlan {
                    actions: vec![GameCommand::SetLine {
                        line: 0,
                        stops: observation.stations.iter().take(2).map(|s| s.id).collect(),
                        closed: false,
                    }]
                }
            )
            .accepted
        );
        deliver(&responses, response);
        receive(app.world_mut());
        let status = app.world().resource::<AgentStatus>();
        assert_eq!(status.decisions, 0);
        assert_eq!(status.rejected, 1);
        assert!(status.message.contains("cidade mudou"));
        assert_eq!(
            app.world().resource::<Runtime>().previous_outcome,
            Some(PreviousOutcome::Discarded)
        );
    }

    #[test]
    fn refused_plan_is_reported_separately_from_discarded_inference() {
        let (mut app, requests, responses) = fixture();
        let mut response = arm(&mut app, Instant::now());
        response.plan.actions = vec![GameCommand::DeployTrain { line: 123 }];
        deliver(&responses, response);
        receive(app.world_mut());
        send_observation(app.world_mut());
        let next = requests.try_recv().unwrap();
        assert_eq!(next.previous_plan, wait_plan());
        assert_eq!(next.previous_outcome, Some(PreviousOutcome::Rejected));
    }

    #[test]
    fn response_with_a_wrong_observation_tick_is_rejected() {
        let (mut app, _requests, responses) = fixture();
        let mut response = arm(&mut app, Instant::now());
        response.observation_tick += 1;
        deliver(&responses, response);
        receive(app.world_mut());
        assert_eq!(app.world().resource::<AgentStatus>().rejected, 1);
        assert_eq!(app.world().resource::<AgentStatus>().decisions, 0);
    }

    #[test]
    fn response_must_echo_exact_revision_even_when_the_layout_is_compatible() {
        let (mut app, _requests, responses) = fixture();
        let mut response = arm(&mut app, Instant::now());
        response.structural_revision ^= 1;
        deliver(&responses, response);
        receive(app.world_mut());
        assert_eq!(app.world().resource::<AgentStatus>().rejected, 1);
    }

    #[test]
    fn old_sessions_and_old_request_ids_cannot_cancel_a_current_decision() {
        let (mut app, _requests, responses) = fixture();
        let mut old_session = arm(&mut app, Instant::now());
        old_session.session_epoch -= 1;
        deliver(&responses, old_session);
        receive(app.world_mut());
        assert_eq!(
            app.world()
                .resource::<Runtime>()
                .pending
                .as_ref()
                .unwrap()
                .request_id,
            12
        );
        let mut old_request = arm(&mut app, Instant::now());
        old_request.request_id -= 1;
        deliver(&responses, old_request);
        receive(app.world_mut());
        assert_eq!(
            app.world()
                .resource::<Runtime>()
                .pending
                .as_ref()
                .unwrap()
                .request_id,
            12
        );
        assert_eq!(app.world().resource::<AgentStatus>().decisions, 0);
        let current = arm(&mut app, Instant::now());
        deliver(&responses, current);
        receive(app.world_mut());
        assert_eq!(app.world().resource::<AgentStatus>().decisions, 1);
    }

    #[test]
    fn stale_transport_errors_do_not_cancel_a_new_request_or_session() {
        let (mut app, _requests, responses) = fixture();
        arm(&mut app, Instant::now());
        for (session_epoch, request_id) in [(3, 11), (2, 12)] {
            responses
                .try_send(TransportResult {
                    session_epoch,
                    request_id,
                    result: Err("old network timeout".into()),
                })
                .unwrap_or_else(|_| panic!("test response channel is available"));
            receive(app.world_mut());
            assert!(app.world().resource::<Runtime>().pending.is_some());
            assert!(
                !app.world()
                    .resource::<AgentStatus>()
                    .message
                    .contains("old network timeout")
            );
        }
        responses
            .try_send(TransportResult {
                session_epoch: 3,
                request_id: 12,
                result: Err("current connection failed".into()),
            })
            .unwrap_or_else(|_| panic!("test response channel is available"));
        receive(app.world_mut());
        assert!(app.world().resource::<Runtime>().pending.is_none());
        assert!(
            app.world()
                .resource::<AgentStatus>()
                .message
                .contains("current connection failed")
        );
    }

    #[test]
    fn queue_pressure_score_and_train_motion_do_not_change_structural_revision() {
        let (mut app, _requests, responses) = fixture();
        let public = observe_world(app.world_mut(), 0);
        assert!(
            apply_plan(
                app.world_mut(),
                &ActionPlan {
                    actions: vec![
                        GameCommand::SetLine {
                            line: 0,
                            stops: public.stations.iter().take(2).map(|s| s.id).collect(),
                            closed: false
                        },
                        GameCommand::DeployTrain { line: 0 },
                    ]
                }
            )
            .accepted
        );
        let response = arm(&mut app, Instant::now());
        let before = observe_world(app.world_mut(), 80);
        let world = app.world_mut();
        let station = world
            .query_filtered::<Entity, With<StationQueue>>()
            .iter(world)
            .next()
            .unwrap();
        world
            .get_mut::<StationQueue>(station)
            .unwrap()
            .passengers
            .push_back(Passenger::new(Shape::Circle));
        world
            .get_mut::<crate::game::state::Overcrowding>(station)
            .unwrap()
            .seconds = 10.;
        world.resource_mut::<PassengerStats>().delivered += 1;
        world.resource_mut::<GameClock>().elapsed += 0.1;
        for (mut train, mut pose, mut onboard) in world
            .query::<(&mut Train, &mut Transform, &mut Onboard)>()
            .iter_mut(world)
        {
            train.distance += 1.;
            pose.translation.x += 10.;
            pose.rotate_z(0.1);
            onboard.passengers.push(Passenger::new(Shape::Triangle));
        }
        let after = observe_world(app.world_mut(), 81);
        assert_ne!(before.stations, after.stations);
        assert_ne!(before.trains, after.trains);
        assert_eq!(before.revision, after.revision);
        deliver(&responses, response);
        receive(app.world_mut());
        assert_eq!(app.world().resource::<AgentStatus>().decisions, 1);
    }

    #[test]
    fn camera_zoom_preserves_a_pending_edit_but_moving_a_visible_station_invalidates_it() {
        let (mut app, _requests, responses) = fixture();
        app.world_mut().resource_mut::<GameClock>().elapsed = 180.;
        let mut response = arm(&mut app, Instant::now());
        let before = observe_world(app.world_mut(), 80);
        response.plan.actions = vec![GameCommand::SetLine {
            line: 0,
            closed: false,
            stops: before.stations.iter().take(2).map(|s| s.id).collect(),
        }];
        app.world_mut().resource_mut::<GameClock>().elapsed += 0.1;
        app.world_mut().resource_mut::<Runtime>().tick = 86;
        let after = observe_world(app.world_mut(), 86);
        assert_ne!(before.revision, after.revision);
        assert!(before.structure_compatible(&after));
        deliver(&responses, response);
        receive(app.world_mut());
        assert_eq!(app.world().resource::<AgentStatus>().decisions, 1);
        let response = arm(&mut app, Instant::now());
        let world = app.world_mut();
        let mut stations = world.query::<&mut crate::game::stations::Station>();
        stations.iter_mut(world).next().unwrap().position.x += 4.;
        deliver(&responses, response);
        receive(app.world_mut());
        assert_eq!(app.world().resource::<AgentStatus>().decisions, 1);
        assert_eq!(app.world().resource::<AgentStatus>().rejected, 1);
    }

    #[test]
    fn visible_identity_resources_and_upgrade_changes_are_always_incompatible() {
        let (mut app, _, _) = fixture();
        let public = observe_world(app.world_mut(), 0);
        for edit in [
            (|o: &mut PublicObservation| o.stations[0].id += 50) as fn(&mut PublicObservation),
            |o| o.stations[0].interchange = !o.stations[0].interchange,
            |o| o.stations.truncate(1),
            |o| o.stations[0].x += 0.4, // One pixel on London's stationary opening grid.
            |o| o.lines[0].stops = vec![o.stations[0].id],
            |o| o.stock.tunnels += 1,
            |o| o.upgrade_offers.push("Carriage".into()),
            |o| o.terminal = true,
        ] {
            let mut after = public.clone();
            after.tick += 1;
            edit(&mut after);
            assert!(!public.structure_compatible(&after));
        }
    }

    #[test]
    fn zoom_does_not_wake_the_policy_and_structural_wakeups_preserve_the_next_heartbeat() {
        let (mut app, requests, _) = fixture();
        app.world_mut().resource_mut::<GameClock>().elapsed = 180.;
        send_observation(app.world_mut());
        let first = requests.try_recv().unwrap();
        assert_eq!(first.observation_tick, 0);
        assert_eq!(first.previous_outcome, None);
        app.world_mut().resource_mut::<Runtime>().pending = None;
        app.world_mut().resource_mut::<Runtime>().tick = 6;
        app.world_mut().resource_mut::<GameClock>().elapsed += 0.1;
        send_observation(app.world_mut());
        assert!(requests.try_recv().is_err());
        app.world_mut().resource_mut::<Network>().lines[0].closed = true;
        send_observation(app.world_mut());
        assert_eq!(requests.try_recv().unwrap().observation_tick, 6);
        let mut runtime = app.world_mut().resource_mut::<Runtime>();
        runtime.pending = None;
        runtime.tick = 60;
        runtime.config.observation_period = Duration::from_secs(10);
        send_observation(app.world_mut());
        assert_eq!(requests.try_recv().unwrap().observation_tick, 60);
    }

    #[test]
    fn a_full_mailbox_and_a_silent_worker_allow_fixed_ticks_to_continue() {
        let (mut app, requests, _responses) = fixture();
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_nanos(
            16_666_667,
        )));
        for _ in 0..120 {
            app.update();
        }
        assert_eq!(app.world().resource::<Runtime>().tick, 120);
        assert!(app.world().resource::<GameClock>().elapsed > 1.9);
        assert!(app.world().resource::<Runtime>().pending.is_some());
        assert!(requests.try_recv().is_ok());
        assert!(matches!(
            requests.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
        // Leave a queued request while permitting another attempt. try_send must
        // retain a single item and return without waiting for a receiver.
        app.world_mut().resource_mut::<Runtime>().pending = None;
        app.world_mut().resource_mut::<Runtime>().last_request = None;
        send_observation(app.world_mut());
        app.world_mut().resource_mut::<Runtime>().pending = None;
        app.world_mut().resource_mut::<Runtime>().last_request = None;
        send_observation(app.world_mut());
        assert!(app.world().resource::<Runtime>().pending.is_none());
        assert!(requests.try_recv().is_ok());
        assert!(matches!(
            requests.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
    }

    #[test]
    fn resetting_the_session_invalidates_pending_work_and_public_history() {
        let (mut app, _requests, responses) = fixture();
        let response = arm(&mut app, Instant::now());
        let public = observe_world(app.world_mut(), 80);
        app.world_mut()
            .resource_mut::<Runtime>()
            .history
            .push_back(public);
        app.world_mut().trigger(SessionReset);
        let runtime = app.world().resource::<Runtime>();
        assert_eq!(runtime.epoch, 4);
        assert_eq!(runtime.tick, 0);
        assert!(runtime.pending.is_none());
        assert!(runtime.history.is_empty());
        deliver(&responses, response);
        receive(app.world_mut());
        assert_eq!(app.world().resource::<AgentStatus>().decisions, 0);
    }

    #[test]
    fn a_full_request_mailbox_preserves_the_last_accepted_plan_for_retry() {
        let (mut app, requests, _responses) = fixture();
        send_observation(app.world_mut());
        let remembered = ActionPlan {
            actions: vec![GameCommand::RecallTrain { line: 0 }],
        };
        {
            let mut runtime = app.world_mut().resource_mut::<Runtime>();
            runtime.pending = None;
            runtime.last_request = None;
            runtime.previous_plan = remembered.clone();
            runtime.previous_outcome = Some(PreviousOutcome::Accepted);
        }
        send_observation(app.world_mut());
        assert_eq!(app.world().resource::<Runtime>().previous_plan, remembered);
        assert!(app.world().resource::<Runtime>().pending.is_none());
        let old = requests.try_recv().unwrap();
        assert_eq!(old.previous_plan, wait_plan());
        assert_eq!(old.previous_outcome, None);
        send_observation(app.world_mut());
        let next = requests.try_recv().unwrap();
        assert_eq!(next.previous_plan, remembered);
        assert_eq!(next.previous_outcome, Some(PreviousOutcome::Accepted));
        assert_eq!(app.world().resource::<Runtime>().previous_plan, wait_plan());
    }

    #[test]
    fn disabling_and_reenabling_control_invalidates_inflight_work_and_belief_history() {
        let (mut app, _requests, responses) = fixture();
        let stale = arm(&mut app, Instant::now());
        let public = observe_world(app.world_mut(), 80);
        app.world_mut()
            .resource_mut::<Runtime>()
            .history
            .push_back(public);
        app.world_mut().resource_mut::<Runtime>().previous_plan = ActionPlan {
            actions: vec![GameCommand::RecallTrain { line: 0 }],
        };
        app.world_mut().resource_mut::<AgentStatus>().enabled = false;
        receive(app.world_mut());
        let runtime = app.world().resource::<Runtime>();
        assert_eq!(runtime.epoch, 4);
        assert!(runtime.pending.is_none());
        assert!(runtime.history.is_empty());
        assert_eq!(runtime.previous_plan, wait_plan());
        app.world_mut().resource_mut::<AgentStatus>().enabled = true;
        receive(app.world_mut());
        assert_eq!(app.world().resource::<Runtime>().epoch, 5);
        deliver(&responses, stale);
        receive(app.world_mut());
        assert_eq!(app.world().resource::<AgentStatus>().decisions, 0);
        assert!(app.world().resource::<Runtime>().pending.is_none());
    }

    #[test]
    fn protocol_version_is_required_and_an_unknown_version_is_rejected() {
        let (mut app, _requests, responses) = fixture();
        assert!(
            serde_json::from_value::<Response>(serde_json::json!({
                "session_epoch": 3, "request_id": 12, "observation_tick": 80,
                "structural_revision": 0, "plan": {"actions":[]},
            }))
            .is_err()
        );
        let mut response = arm(&mut app, Instant::now());
        response.protocol_version = 2;
        deliver(&responses, response);
        receive(app.world_mut());
        assert_eq!(app.world().resource::<AgentStatus>().rejected, 1);
        assert_eq!(app.world().resource::<AgentStatus>().decisions, 0);
    }
}

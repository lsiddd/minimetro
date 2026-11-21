//! Reusable deterministic campaign; no desktop plugins or implicit filesystem paths.
use bevy::{prelude::*, time::TimeUpdateStrategy};
use mini_metro::{
    application::session::SessionAction,
    build_seeded_headless_app,
    game::{
        creative::CreativeEditor,
        fleet::{Fleet, FleetCommand, FleetUsage, RollingStock, StockReservations},
        interchanges::{InstallInterchange, Interchange, InterchangeStock},
        modes::{GameMode, ModeSelection},
        network::{Line, Network},
        passengers::{Onboard, Passenger, PassengerStats, StationQueue, TRAIN_CAPACITY},
        progression::WeeklyProgress,
        random::SessionSeed,
        simulation::{RailLeg, Train, TrainMotion},
        state::{GameClock, GameState, Overcrowding},
        stations::Station,
        terrain::{Terrain, TunnelBudget, allocations},
        transfers::PendingTransfer,
    },
    platform::persistence::{load_session, save_session},
};
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File},
    io::{BufWriter, Write},
    path::PathBuf,
    time::{Duration, Instant},
};

pub struct Config {
    pub seed: u64,
    pub steps: u64,
    pub artifacts: PathBuf,
}

#[derive(Debug, Default, serde::Serialize)]
pub struct Report {
    pub seed: u64,
    pub updates: u64,
    pub simulated_seconds: f64,
    pub delivered: u64,
    pub restarts: u64,
    pub upgrades: u64,
    pub edits: u64,
    pub checkpoints: u64,
    pub frozen_checks: u64,
    pub wall_seconds: f64,
    pub signature: String,
}

pub fn fixture(seed: u64) -> App {
    let mut app = build_seeded_headless_app(seed);
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_nanos(
        16_666_667,
    )));
    app.update();
    app
}

/// A semantic signature ignores allocator-specific entity IDs and derived caches.
/// Includes every passenger's destination, journey counters and physical location.
pub fn signature(world: &mut World) -> String {
    let mut stations = world
        .query::<(Entity, &Station)>()
        .iter(world)
        .map(|(id, station)| (id, station.clone()))
        .collect::<Vec<_>>();
    stations.sort_by(|a, b| {
        a.1.position
            .x
            .total_cmp(&b.1.position.x)
            .then(a.1.position.y.total_cmp(&b.1.position.y))
    });
    let indices = stations
        .iter()
        .enumerate()
        .map(|(i, (id, _))| (*id, i))
        .collect::<HashMap<_, _>>();
    let passengers = |items: Vec<&Passenger>| {
        items
            .into_iter()
            .map(|p| (p.destination, p.distance, p.waiting, p.transfers))
            .collect::<Vec<_>>()
    };
    let queues = stations
        .iter()
        .map(|(id, s)| {
            let q = world.get::<StationQueue>(*id).unwrap();
            (
                s.shape,
                s.position.to_array(),
                q.capacity,
                q.passengers
                    .iter()
                    .map(|p| (p.destination, p.distance, q.waiting_time(p), p.transfers))
                    .collect::<Vec<_>>(),
                world.get::<Overcrowding>(*id).unwrap().seconds,
                world.get::<Interchange>(*id).is_some(),
            )
        })
        .collect::<Vec<_>>();
    let lines = world
        .resource::<Network>()
        .lines
        .iter()
        .map(|line| {
            (
                line.closed,
                line.stops.iter().map(|id| indices[id]).collect::<Vec<_>>(),
            )
        })
        .collect::<Vec<_>>();
    let mut trains = world
        .query::<(&Train, &RailLeg, &RollingStock, &Onboard, &TrainMotion)>()
        .iter(world)
        .map(|(t, leg, stock, onboard, motion)| {
            ron::to_string(&(
                t.line,
                indices[&leg.from],
                indices[&leg.to],
                t.distance,
                t.direction,
                t.dwell,
                motion.speed,
                motion.stop_at_next,
                stock.carriages,
                onboard.capacity,
                passengers(onboard.passengers.iter().collect()),
                leg.path
                    .points()
                    .iter()
                    .map(|p| p.to_array())
                    .collect::<Vec<_>>(),
            ))
            .unwrap()
        })
        .collect::<Vec<_>>();
    trains.sort();
    let fleet = world.resource::<Fleet>();
    ron::to_string(&(
        queues,
        lines,
        trains,
        world.resource::<GameClock>(),
        world.resource::<PassengerStats>(),
        (fleet.locomotives, fleet.carriages),
        world.resource::<WeeklyProgress>(),
        world.resource::<SessionSeed>(),
        world.resource::<Network>().unlocked,
        world.resource::<CreativeEditor>(),
        world.resource::<ModeSelection>(),
    ))
    .unwrap()
}

/// Run after schedules and deferred commands have completed, never mid-service.
pub fn assert_invariants(world: &mut World) {
    let stations = world
        .query::<(Entity, &Station, &StationQueue, &Overcrowding)>()
        .iter(world)
        .map(|(id, station, queue, pressure)| {
            assert!(station.position.is_finite());
            assert!(pressure.seconds.is_finite() && pressure.seconds >= 0.);
            for p in &queue.passengers {
                assert_passenger(p);
            }
            (id, queue.passengers.len())
        })
        .collect::<HashMap<_, _>>();
    let network = world.resource::<Network>();
    assert!((1..=network.lines.len()).contains(&network.unlocked));
    assert!(network.selected < network.unlocked);
    for line in &network.lines {
        assert!(
            line.stops.iter().all(|id| stations.contains_key(id)),
            "Dangling route station"
        );
        assert_eq!(
            line.stops.len(),
            line.stops.iter().collect::<HashSet<_>>().len()
        );
        assert!(!line.closed || line.stops.len() >= 3);
    }
    let unlocked = network.unlocked;
    let mut riding = 0;
    let mut carriages = 0;
    let mut count = 0;
    for (train, leg, stock, onboard, pending, motion) in world
        .query::<(
            &Train,
            &RailLeg,
            &RollingStock,
            &Onboard,
            Option<&PendingTransfer>,
            &TrainMotion,
        )>()
        .iter(world)
    {
        count += 1;
        assert!(train.line < unlocked);
        assert!(
            train.distance.is_finite()
                && train.distance >= 0.
                && train.distance <= leg.path.length() + 0.01
        );
        assert!(train.dwell.is_finite() && train.dwell >= 0.);
        assert!(motion.speed.is_finite() && (0. ..=motion.max_speed()).contains(&motion.speed));
        assert!(matches!(train.direction, -1 | 1));
        assert!(stations.contains_key(&leg.from) && stations.contains_key(&leg.to));
        assert!(leg.path.length().is_finite() && leg.path.length() >= 0.);
        assert!(leg.path.points().iter().all(|p| p.is_finite()));
        assert!(stock.carriages <= world.resource::<Fleet>().carriages);
        assert_eq!(onboard.capacity, TRAIN_CAPACITY * (1 + stock.carriages));
        assert!(onboard.passengers.len() <= onboard.capacity);
        for p in &onboard.passengers {
            assert_passenger(p);
        }
        if let Some(PendingTransfer::Carriage {
            target: Some(id), ..
        }) = pending
        {
            assert!(
                world.get::<Train>(*id).is_some(),
                "Dangling transfer target"
            );
        }
        riding += onboard.passengers.len();
        carriages += stock.carriages;
    }
    let displaced = &world.resource::<CreativeEditor>().displaced;
    for p in displaced {
        assert_passenger(p);
    }
    let stats = world.resource::<PassengerStats>();
    assert_eq!(
        stats.generated,
        stats.delivered + (stations.values().sum::<usize>() + riding + displaced.len()) as u64,
        "Passenger conservation"
    );
    for value in [
        stats.delivered_distance,
        stats.delivered_waiting,
        stats.train_distance,
    ] {
        assert!(value.is_finite() && value >= 0.);
    }
    let fleet = world.resource::<Fleet>();
    let held = world.resource::<StockReservations>();
    assert!(
        count + held.locomotives <= fleet.locomotives,
        "Locomotive budget"
    );
    assert!(
        carriages + held.carriages <= fleet.carriages,
        "Carriage budget"
    );
    let usage = world.resource::<FleetUsage>();
    assert_eq!(
        usage.locomotives_free,
        fleet.locomotives - count - held.locomotives
    );
    assert_eq!(
        usage.carriages_free,
        fleet.carriages - carriages - held.carriages
    );
    if world.resource::<ModeSelection>().active != GameMode::Creative {
        let limit = world
            .resource::<mini_metro::game::maps::MapSelection>()
            .active
            .rules()
            .trains_per_line();
        assert!(usage.line_load.0.iter().all(|n| *n <= limit));
    }
    let installed = world.query::<&Interchange>().iter(world).count();
    assert!(installed <= world.resource::<InterchangeStock>().total);
    assert!(
        world
            .resource::<mini_metro::game::terrain::TunnelUsage>()
            .used
            <= world.resource::<TunnelBudget>().total,
        "Tunnel budget"
    );
    assert!(world.resource::<GameClock>().elapsed.is_finite());
}

fn assert_passenger(p: &Passenger) {
    assert!(p.distance.is_finite() && p.distance >= 0.);
    assert!(p.waiting.is_finite() && p.waiting >= 0.);
}

struct Campaign {
    app: App,
    config: Config,
    report: Report,
    log: BufWriter<File>,
}
impl Campaign {
    fn log(&mut self, action: impl std::fmt::Debug) {
        writeln!(self.log, "{} {action:?}", self.report.updates).unwrap();
        self.log.flush().unwrap();
    }
    fn action(&mut self, action: SessionAction) {
        self.log(action);
        self.app.world_mut().write_message(action);
    }
    fn tick(&mut self) {
        let before = self.app.world().resource::<GameClock>().elapsed;
        let delivered = self.app.world().resource::<PassengerStats>().delivered;
        self.report.updates += 1;
        self.app.update();
        assert_invariants(self.app.world_mut());
        let after = self.app.world().resource::<GameClock>().elapsed;
        self.report.simulated_seconds += (after - before).max(0.);
        self.report.delivered += self
            .app
            .world()
            .resource::<PassengerStats>()
            .delivered
            .saturating_sub(delivered);
    }
    fn wait_for(&mut self, state: GameState) {
        for _ in 0..12 {
            if *self.app.world().resource::<State<GameState>>().get() == state {
                return;
            }
            self.tick();
        }
        panic!("Timed out waiting for {state:?}");
    }
    fn freeze(&mut self, open: SessionAction, state: GameState, close: SessionAction) {
        if self
            .app
            .world()
            .resource::<WeeklyProgress>()
            .offers
            .is_some()
            || self
                .app
                .world()
                .resource::<mini_metro::game::state::GameResult>()
                .station
                .is_some()
        {
            return;
        }
        self.action(open);
        self.wait_for(state);
        let before = signature(self.app.world_mut());
        for _ in 0..30 {
            self.tick();
        }
        assert_eq!(
            signature(self.app.world_mut()),
            before,
            "Simulation advanced through {state:?}"
        );
        self.report.frozen_checks += 1;
        self.action(close);
        self.wait_for(GameState::Playing);
    }
    fn edit(&mut self) {
        let world = self.app.world_mut();
        let mut ids = world
            .query_filtered::<Entity, With<Station>>()
            .iter(world)
            .collect::<Vec<_>>();
        ids.sort_by_key(|id| id.to_bits());
        let positions = world
            .query::<(Entity, &Station)>()
            .iter(world)
            .map(|(id, s)| (id, s.position))
            .collect();
        let occupied = world
            .query::<(&Train, &RailLeg)>()
            .iter(world)
            .map(|(t, leg)| (t.line, leg.from, leg.to, leg.path.clone()))
            .collect::<Vec<_>>();
        // Every branch shares a hub. Reverse alternate revisions to exercise occupied old rails.
        for line in 0..3 {
            let mut stops = vec![ids[0]];
            stops.extend(
                ids.iter()
                    .skip(1)
                    .enumerate()
                    .filter(|(i, _)| i % 3 == line)
                    .map(|(_, id)| *id),
            );
            if stops.len() < 2 {
                continue;
            }
            if (self.report.edits / 3) % 2 == 1 {
                stops.reverse();
            }
            let route = Line {
                stops,
                closed: false,
            };
            if allocations(
                world.resource::<Terrain>(),
                world.resource::<Network>(),
                Some((line, &route)),
                &positions,
                &occupied,
            )
            .len()
                > world.resource::<TunnelBudget>().total
            {
                continue;
            }
            let mode = world.resource::<ModeSelection>().active;
            if world
                .resource_mut::<Network>()
                .replace_line(line, route.clone(), mode)
            {
                self.report.edits += 1;
                writeln!(self.log, "{} line {line} {route:?}", self.report.updates).unwrap();
            }
            world.write_message(FleetCommand::Deploy(line));
            world.write_message(FleetCommand::Attach(line));
            writeln!(
                self.log,
                "{} fleet Deploy({line}), Attach({line})",
                self.report.updates
            )
            .unwrap();
        }
        if self.report.edits.is_multiple_of(5) {
            world.write_message(FleetCommand::Recall(0));
            writeln!(self.log, "{} fleet Recall(0)", self.report.updates).unwrap();
        }
        if world.resource::<InterchangeStock>().total > 0 {
            world.write_message(InstallInterchange(ids[0]));
            writeln!(self.log, "{} interchange {:?}", self.report.updates, ids[0]).unwrap();
        }
        self.log.flush().unwrap();
    }
    fn checkpoint(&mut self) {
        if self
            .app
            .world()
            .resource::<WeeklyProgress>()
            .offers
            .is_some()
            || self
                .app
                .world()
                .resource::<mini_metro::game::state::GameResult>()
                .station
                .is_some()
        {
            return;
        }
        // Flush a real adapter file, then restore into a fresh app with fresh entity allocation.
        let path = self.config.artifacts.join("checkpoint.ron");
        self.freeze(
            SessionAction::Pause,
            GameState::Paused,
            SessionAction::Resume,
        );
        self.action(SessionAction::Pause);
        self.wait_for(GameState::Paused);
        let expected = signature(self.app.world_mut());
        save_session(self.app.world_mut(), &path).expect("Save checkpoint");
        let mut restored = fixture(self.config.seed);
        assert!(load_session(restored.world_mut(), &path).expect("Load checkpoint"));
        assert_eq!(
            signature(restored.world_mut()),
            expected,
            "Checkpoint changed simulation state"
        );
        assert_eq!(
            *restored.world().resource::<SessionSeed>(),
            SessionSeed(Some(self.config.seed))
        );
        restored.update();
        restored.world_mut().write_message(SessionAction::Resume);
        self.action(SessionAction::Resume);
        for _ in 0..180 {
            self.tick();
            restored.update();
        }
        assert_invariants(restored.world_mut());
        assert_eq!(
            signature(self.app.world_mut()),
            signature(restored.world_mut()),
            "Restored RNG and simulation diverged"
        );
        self.app = restored;
        self.report.checkpoints += 1;
        self.log("restored checkpoint");
    }
    fn drive(&mut self) {
        self.action(SessionAction::NewGame);
        self.wait_for(GameState::Playing);
        let mut next_edit = 0;
        let mut next_audit = 600;
        let mut next_checkpoint = 1800;
        while self.report.updates < self.config.steps {
            match *self.app.world().resource::<State<GameState>>().get() {
                GameState::Upgrade => {
                    if self
                        .app
                        .world()
                        .resource::<WeeklyProgress>()
                        .offers
                        .is_none()
                    {
                        self.tick();
                        continue;
                    }
                    let before = signature(self.app.world_mut());
                    for _ in 0..10 {
                        self.tick();
                    }
                    assert_eq!(
                        signature(self.app.world_mut()),
                        before,
                        "Upgrade modal must freeze simulation"
                    );
                    let choice = (self.report.upgrades % 2) as usize;
                    if self
                        .app
                        .world()
                        .resource::<WeeklyProgress>()
                        .locomotive_pending
                    {
                        self.action(SessionAction::AcknowledgeLocomotive);
                    }
                    self.action(SessionAction::ChooseUpgrade(choice));
                    self.report.upgrades += 1;
                    self.wait_for(GameState::Playing);
                }
                GameState::GameOver => {}
                GameState::Playing => {
                    if self
                        .app
                        .world()
                        .resource::<WeeklyProgress>()
                        .offers
                        .is_some()
                        || self
                            .app
                            .world()
                            .resource::<mini_metro::game::state::GameResult>()
                            .station
                            .is_some()
                    {
                        self.tick();
                        continue;
                    }
                    if self.report.updates >= next_edit {
                        self.edit();
                        next_edit = self.report.updates + 120;
                    }
                    if self.report.updates >= next_audit {
                        for (open, state, close) in [
                            (
                                SessionAction::Pause,
                                GameState::Paused,
                                SessionAction::Resume,
                            ),
                            (
                                SessionAction::OpenGuide,
                                GameState::Guide,
                                SessionAction::CloseGuide,
                            ),
                            (
                                SessionAction::OpenStatistics,
                                GameState::Statistics,
                                SessionAction::CloseStatistics,
                            ),
                        ] {
                            self.freeze(open, state, close);
                        }
                        next_audit = self.report.updates + 2400;
                    }
                    if self.report.updates >= next_checkpoint {
                        self.checkpoint();
                        next_checkpoint = self.report.updates + 6000;
                    }
                }
                _ => {}
            }
            // Handle defeat without waiting forever in a modal. Restart through the real use case.
            if *self.app.world().resource::<State<GameState>>().get() == GameState::GameOver {
                let before = signature(self.app.world_mut());
                for _ in 0..10 {
                    self.tick();
                }
                assert_eq!(signature(self.app.world_mut()), before);
                self.action(SessionAction::NewGame);
                self.report.restarts += 1;
                self.wait_for(GameState::Playing);
                next_edit = 0;
            }
            self.tick();
        }
        assert!(
            self.report.simulated_seconds > self.config.steps as f64 / 120.,
            "Campaign stalled in a modal"
        );
        if self.config.steps >= 3000 {
            assert!(self.report.delivered > 0 && self.report.edits > 0);
            assert!(self.report.checkpoints > 0 && self.report.frozen_checks >= 3);
        }
        self.report.signature = signature(self.app.world_mut());
    }
}

pub fn run(config: Config) -> Report {
    assert!(config.steps >= 1);
    fs::create_dir_all(&config.artifacts).unwrap();
    let log = BufWriter::new(File::create(config.artifacts.join("actions.log")).unwrap());
    let mut campaign = Campaign {
        app: fixture(config.seed),
        report: Report {
            seed: config.seed,
            ..Default::default()
        },
        config,
        log,
    };
    let command = format!(
        "cargo run --locked --example simulation_campaign -- --seed {} --steps {}\n",
        campaign.config.seed, campaign.config.steps
    );
    fs::write(campaign.config.artifacts.join("reproduce.sh"), command).unwrap();
    let started = Instant::now();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| campaign.drive()));
    campaign.report.wall_seconds = started.elapsed().as_secs_f64();
    if let Err(error) = result {
        let snapshot = save_session(
            campaign.app.world_mut(),
            &campaign.config.artifacts.join("failure.ron"),
        );
        let message = error
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| error.downcast_ref::<&str>().copied())
            .unwrap_or("non-string panic");
        let diagnostic = format!(
            "seed={} update={}\n{message}\nsnapshot={snapshot:?}\n",
            campaign.config.seed, campaign.report.updates
        );
        fs::write(campaign.config.artifacts.join("failure.txt"), diagnostic).unwrap();
        std::panic::resume_unwind(error);
    }
    fs::write(
        campaign.config.artifacts.join("report.ron"),
        ron::ser::to_string_pretty(&campaign.report, Default::default()).unwrap(),
    )
    .unwrap();
    campaign.report
}

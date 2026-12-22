//! Exact fixed-step controller for collectors and evaluation, without devices or sleeps.
use super::observation::{ObservationCache, PublicObservation, observe_world_cached};
use crate::game::snapshot::Snapshot;
use crate::{
    application::session::SessionAction,
    game::{
        commands::{self, ActionPlan, CommandOutcome},
        maps::{CityMap, MapSelection},
        modes::{GameMode, ModeSelection},
        passengers::PassengerStats,
        progression::WeeklyProgress,
        simulation::{RailLeg, Transit},
        state::{GameResult, GameState},
        stations::Station,
        terrain::TunnelUsage,
    },
};
use bevy::{
    ecs::message::{MessageRegistry, ShouldUpdateMessages},
    prelude::*,
    time::TimeUpdateStrategy,
};
use serde::Serialize;
use std::time::Duration;

pub const TICK_DURATION: Duration = Duration::from_nanos(16_666_667);
mod entities;
mod events;
use entities::EntityHistory;
pub use events::{Window as DecisionWindow, interruptible, valid_control};

#[derive(Resource, Default)]
struct HeadlessState {
    tick: u64,
    entities: EntityHistory,
}
fn count_tick(mut state: ResMut<HeadlessState>) {
    state.tick += 1;
}

#[derive(Clone, Copy)]
struct SessionStart {
    seed: u64,
    map: CityMap,
    mode: GameMode,
}

/// Privileged replay data. This type has no Serialize implementation and must
/// never cross the public observation/scenario interface.
#[derive(Clone)]
pub struct ExactCheckpoint {
    snapshot: Snapshot,
    start: SessionStart,
    entities: EntityHistory,
    tick: u64,
    state: GameState,
    result: (Option<u64>, u64, u32),
    real: Time<Real>,
    virtual_time: Time<Virtual>,
    fixed: Time<Fixed>,
    generic: Time,
}
#[derive(Debug, Clone, Serialize)]
pub struct StepResult {
    pub observation: PublicObservation,
    pub reward: f64,
    pub terminal: bool,
    pub truncated: bool,
    pub executed_ticks: u64,
}

pub struct Simulator {
    start: SessionStart,
    pub(crate) app: App,
    pub(super) observation_cache: ObservationCache,
    decision_window: Option<events::Window>,
    transit: Option<Transit>,
}
impl Simulator {
    pub fn new(seed: u64) -> Self {
        Self::with_map_mode(seed, CityMap::London, GameMode::Normal)
    }
    pub fn with_map_mode(seed: u64, map: CityMap, mode: GameMode) -> Self {
        let start = SessionStart { seed, map, mode };
        let mut app = Self::session_app(start);
        let world = app.world_mut();
        // At time zero only NewGame is queued. Run the same startup and reset
        // systems (including both station allocations) without building the
        // editor, fleet command and fixed-loop schedules for every hypothesis.
        use bevy::ecs::system::RunSystemOnce;
        world
            .resource_mut::<bevy::app::MainScheduleOrder>()
            .startup_labels
            .clear();
        world.run_schedule(StateTransition);
        world
            .run_system_once(crate::game::stations::initial_stations)
            .expect("station resources");
        world.run_schedule(First);
        crate::application::session::dispatch(world);
        world.flush();
        crate::game::statistics::sample_session(world);
        world.run_schedule(PostUpdate);
        world.clear_trackers();
        Self::initialized(start, app)
    }
    fn session_app(SessionStart { seed, map, mode }: SessionStart) -> App {
        let mut app = crate::build_seeded_headless_app(seed);
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO))
            .init_resource::<HeadlessState>()
            .add_systems(FixedUpdate, count_tick);
        EntityHistory::track(app.world_mut());
        // Explicit scenarios may request every supported city and mode.
        if map == CityMap::London && mode == GameMode::Extreme {
            app.world_mut()
                .resource_mut::<crate::game::records::AchievementProgress>()
                .london_one_tunnel = true;
        }
        app.world_mut().resource_mut::<MapSelection>().selected = map;
        app.world_mut().resource_mut::<ModeSelection>().selected = mode;
        app.world_mut().write_message(SessionAction::NewGame);
        app
    }
    fn initialized(start: SessionStart, mut app: App) -> Self {
        Self::commit_state(app.world_mut());
        commands::sync_object_ids(app.world_mut());
        app.insert_resource(TimeUpdateStrategy::ManualDuration(TICK_DURATION));
        // Every restored world starts after the same initialization.
        app.world_mut().resource_mut::<HeadlessState>().entities = EntityHistory::default();
        Self {
            start,
            observation_cache: ObservationCache::new(app.world_mut()),
            decision_window: None,
            transit: None,
            app,
        }
    }
    fn tick(&self) -> u64 {
        self.app.world().resource::<HeadlessState>().tick
    }
    pub(super) fn set_tick(&mut self, tick: u64) {
        self.app.world_mut().resource_mut::<HeadlessState>().tick = tick;
    }
    pub fn observe(&mut self) -> PublicObservation {
        let tick = self.tick();
        observe_world_cached(
            self.app.world_mut(),
            tick,
            &mut self.observation_cache,
            None,
        )
    }
    /// Commands execute synchronously at the boundary before the next fixed tick.
    pub fn apply_plan(&mut self, plan: &ActionPlan) -> CommandOutcome {
        let outcome = commands::apply_plan(self.app.world_mut(), plan);
        Self::commit_state(self.app.world_mut());
        outcome
    }
    fn pending_state(world: &World) -> bool {
        !matches!(
            *world.resource::<NextState<GameState>>(),
            NextState::Unchanged
        )
    }
    fn commit_state(world: &mut World) {
        if Self::pending_state(world) {
            world.run_schedule(StateTransition);
        }
    }

    fn stopped(world: &World) -> bool {
        *world.resource::<State<GameState>>().get() == GameState::GameOver
            || world.resource::<GameResult>().station.is_some()
            || world.resource::<WeeklyProgress>().offers.is_some()
    }

    fn run_ticks(
        world: &mut World,
        messages: &mut MessageRegistry,
        fixed_update: &mut Schedule,
        post_update: &mut Schedule,
        count: u64,
        mut events: Option<&mut events::Window>,
        transit: &mut Option<Transit>,
    ) {
        let audit = world.contains_resource::<super::audit::ServiceAudit>();
        let mut geometry = world.query_filtered::<(), Or<(Changed<RailLeg>, Changed<Station>)>>();
        let mut delivered = world.resource::<PassengerStats>().delivered;
        let mut last_update = world.change_tick();
        let mut i = 0;
        let mut next_attempt = 0;
        while i < count {
            if i != 0 {
                world
                    .resource_mut::<Time<Real>>()
                    .update_with_duration(TICK_DURATION);
                world
                    .resource_mut::<Time<Virtual>>()
                    .advance_by(TICK_DURATION);
                messages.run_updates(world, last_update);
                last_update = world.change_tick();
            }
            let mut fixed = world.resource_mut::<Time<Fixed>>();
            fixed.advance_by(TICK_DURATION);
            *world.resource_mut::<Time>() = fixed.as_generic();
            fixed_update.run(world);
            *world.resource_mut::<Time>() = world.resource::<Time<Virtual>>().as_generic();
            let transition = Self::pending_state(world);
            let interrupted = events
                .as_mut()
                .is_some_and(|window| window.interrupted(world));
            let boundary = i == 0 || i + 1 == count || transition || interrupted;
            let score = world.resource::<PassengerStats>().delivered;
            // Stock and records are read at decision boundaries. Preserve changes
            // to scores and occupied crossings inside a decision for achievements.
            if boundary
                || audit
                || delivered != score
                || geometry.iter(world).next().is_some()
                || world.removed::<RailLeg>().next().is_some()
                || world.removed::<Station>().next().is_some()
            {
                post_update.run(world);
                delivered = score;
            }
            if audit {
                world.run_schedule(Last);
            }
            world.clear_trackers();
            if transition {
                world.run_schedule(StateTransition);
            }
            commands::sync_object_ids(world);
            if transition && Self::stopped(world) {
                if *world.resource::<State<GameState>>().get() == GameState::Upgrade {
                    crate::application::session::acknowledge_locomotive(world);
                }
                break;
            }
            if interrupted {
                break;
            }
            i += 1;
            if !audit && i >= next_attempt && count - i >= 8 {
                let available = (count - i - 1).min(256) as u32;
                let steps = transit.get_or_insert_with(|| Transit::new(world)).run(
                    world,
                    available,
                    events.is_some().then_some(events::CRITICAL),
                );
                if steps == 0 {
                    next_attempt = i + 8;
                } else {
                    let duration = TICK_DURATION * steps;
                    world
                        .resource_mut::<Time<Real>>()
                        .update_with_duration(duration);
                    world.resource_mut::<Time<Virtual>>().advance_by(duration);
                    world.resource_mut::<Time<Fixed>>().advance_by(duration);
                    world.resource_mut::<HeadlessState>().tick += u64::from(steps);
                    // No messages were emitted in transit. The next full tick
                    // performs the second swap of Bevy's two message buffers.
                    messages.run_updates(world, last_update);
                    last_update = world.change_tick();
                    world.clear_trackers();
                    i += u64::from(steps);
                }
            }
        }
    }

    pub fn advance_ticks(&mut self, count: u64) -> StepResult {
        self.advance(count, false)
    }
    /// Stop at the first relevant tick, preserving score and elapsed time for this transition.
    pub fn advance_until_event(&mut self, count: u64) -> StepResult {
        self.advance(count, true)
    }
    fn advance(&mut self, count: u64, interruptible: bool) -> StepResult {
        let started = self.tick();
        let remaining_ticks = u64::MAX - started;
        let limit = count.min(remaining_ticks);
        let world = self.app.world_mut();
        let before = world.resource::<PassengerStats>().delivered;
        if limit > 0 && !Self::stopped(world) {
            let events = interruptible.then(|| {
                if let Some(window) = &mut self.decision_window {
                    window.restart(world);
                }
                self.decision_window
                    .get_or_insert_with(|| events::Window::new(world))
            });
            world.resource_mut::<Time<Virtual>>().set_relative_speed(1.);
            debug_assert_eq!(world.resource::<Time<Fixed>>().timestep(), TICK_DURATION);
            // First consumes the initial Bevy clock and message signals. Every
            // later frame in this interval runs at exactly one fixed timestep.
            world.run_schedule(First);
            world.resource_scope(|world, mut messages: Mut<MessageRegistry>| {
                world.schedule_scope(FixedUpdate, |world, fixed| {
                    world.schedule_scope(PostUpdate, |world, post| {
                        Self::run_ticks(
                            world,
                            &mut messages,
                            fixed,
                            post,
                            limit,
                            events,
                            &mut self.transit,
                        );
                    });
                });
                messages.should_update = ShouldUpdateMessages::Ready;
            });
        }
        let reward = world
            .resource::<PassengerStats>()
            .delivered
            .saturating_sub(before) as f64;
        let tick = world.resource::<HeadlessState>().tick;
        // A zero-tick edit may have changed tracks without running PostUpdate.
        let used_tunnels = (tick != started).then(|| world.resource::<TunnelUsage>().used);
        let observation =
            observe_world_cached(world, tick, &mut self.observation_cache, used_tunnels);
        StepResult {
            terminal: observation.terminal,
            observation,
            reward,
            truncated: tick == u64::MAX && count > remaining_ticks,
            executed_ticks: tick - started,
        }
    }
    pub fn exact_checkpoint(&mut self) -> ExactCheckpoint {
        let snapshot = Snapshot::capture(self.app.world_mut());
        let world = self.app.world();
        let result = world.resource::<GameResult>();
        ExactCheckpoint {
            snapshot,
            start: self.start,
            entities: world.resource::<HeadlessState>().entities.clone(),
            tick: self.tick(),
            state: crate::game::state::command_state(
                world.resource::<State<GameState>>(),
                world.resource::<NextState<GameState>>(),
            ),
            result: (
                result
                    .station
                    .and_then(|entity| commands::object_id(world, entity)),
                result.delivered,
                result.days,
            ),
            real: *world.resource::<Time<Real>>(),
            virtual_time: *world.resource::<Time<Virtual>>(),
            fixed: *world.resource::<Time<Fixed>>(),
            generic: *world.resource::<Time>(),
        }
    }
    pub fn restore(&mut self, checkpoint: &ExactCheckpoint) {
        *self = Self::from_checkpoint(checkpoint, checkpoint.snapshot.clone());
    }
    pub fn fork_training(checkpoint: &ExactCheckpoint, seed: u64) -> Self {
        let mut snapshot = checkpoint.snapshot.clone();
        snapshot.reseed_training(seed);
        Self::from_checkpoint(checkpoint, snapshot)
    }
    fn from_checkpoint(checkpoint: &ExactCheckpoint, snapshot: Snapshot) -> Self {
        // Recreate schedules/cursors so no stale deferred command or message from
        // the abandoned branch can be consumed after restoration.
        let start = checkpoint.start;
        let mut restored = Self::with_map_mode(start.seed, start.map, start.mode);
        let world = restored.app.world_mut();
        checkpoint.entities.replay(world);
        snapshot.restore_to_existing_entities(world);
        world.insert_resource(State::new(checkpoint.state));
        world.insert_resource(NextState::<GameState>::Unchanged);
        let station = checkpoint
            .result
            .0
            .and_then(|id| commands::entity_for(world, id));
        world.insert_resource(GameResult {
            station,
            delivered: checkpoint.result.1,
            days: checkpoint.result.2,
        });
        world.insert_resource(checkpoint.real);
        world.insert_resource(checkpoint.virtual_time);
        world.insert_resource(checkpoint.fixed);
        world.insert_resource(checkpoint.generic);
        *world.resource_mut::<HeadlessState>() = HeadlessState {
            tick: checkpoint.tick,
            entities: checkpoint.entities.clone(),
        };
        world.insert_resource(TimeUpdateStrategy::ManualDuration(TICK_DURATION));
        restored
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{
        commands::GameCommand,
        passengers::{Passenger, PassengerDemand, StationQueue},
        progression::Upgrade,
        state::{GameClock, Overcrowding},
        stations::{CityGenerator, Shape},
    };
    fn connect(simulator: &mut Simulator) {
        let stops = simulator.observe().stations.iter().map(|s| s.id).collect();
        let outcome = simulator.apply_plan(&ActionPlan {
            actions: vec![GameCommand::SetLine {
                line: 0,
                stops,
                closed: false,
            }],
        });
        assert!(outcome.accepted, "{:?}", outcome.reason);
    }
    #[test]
    fn public_train_heading_has_one_westward_bin() {
        use std::f32::consts::{PI, TAU};
        let mut simulator = Simulator::new(42);
        connect(&mut simulator);
        simulator.advance_ticks(1);
        let world = simulator.app.world_mut();
        let train = world
            .query_filtered::<Entity, With<crate::game::simulation::Train>>()
            .single(world)
            .unwrap();
        let bin = TAU / 256.;
        for (angle, expected) in [
            (PI, PI),
            (-PI, PI),
            (PI - bin / 4., PI),
            (-PI + bin / 4., PI),
            (PI - bin, PI - bin),
            (-PI + bin, -PI + bin),
        ] {
            simulator
                .app
                .world_mut()
                .get_mut::<Transform>(train)
                .unwrap()
                .rotation = Quat::from_rotation_z(angle);
            assert_eq!(
                simulator.observe().trains[0].angle,
                expected,
                "heading {angle}"
            );
        }
    }
    #[test]
    fn session_is_ready_before_the_first_tick() {
        use crate::game::{fleet::FleetUsage, statistics::SessionHistory, terrain::TunnelUsage};

        let mut simulator = Simulator::new(42);
        let observation = simulator.observe();
        let world = simulator.app.world();
        assert_eq!(
            *world.resource::<State<GameState>>().get(),
            GameState::Playing
        );
        assert_eq!(observation.tick, 0);
        assert_eq!(
            world.resource::<TunnelUsage>().available,
            observation.stock.tunnels
        );
        assert_eq!(
            world.resource::<FleetUsage>().locomotives_free,
            observation.stock.locomotives
        );
        let days = &world.resource::<SessionHistory>().days;
        assert_eq!(days.len(), 1);
        assert_eq!(days[0].stations, observation.stations.len());
    }

    #[test]
    fn applying_a_plan_and_zero_ticks_does_not_advance_the_clock() {
        let mut simulator = Simulator::new(42);
        connect(&mut simulator);
        let result = simulator.advance_ticks(0);
        assert_eq!(result.executed_ticks, 0);
        assert_eq!(result.observation.tick, 0);
        assert_eq!(simulator.app.world().resource::<GameClock>().elapsed, 0.);
        let result = simulator.advance_ticks(60);
        assert_eq!(result.executed_ticks, 60);
        assert!((simulator.app.world().resource::<GameClock>().elapsed - 1.).abs() < 0.00001);
    }
    fn compare(a: &mut Simulator, b: &mut Simulator) {
        use crate::game::{
            fleet::FleetUsage, interchanges::InterchangeUsage, records::Records,
            terrain::TunnelUsage,
        };
        let (left, right) = (a.app.world(), b.app.world());
        assert_eq!(
            left.resource::<TunnelUsage>(),
            right.resource::<TunnelUsage>()
        );
        assert_eq!(
            left.resource::<FleetUsage>(),
            right.resource::<FleetUsage>()
        );
        assert_eq!(
            left.resource::<InterchangeUsage>(),
            right.resource::<InterchangeUsage>()
        );
        assert_eq!(left.resource::<Records>(), right.resource::<Records>());
        let x = a.exact_checkpoint();
        let y = b.exact_checkpoint();
        assert_eq!(x.tick, y.tick);
        assert_eq!(x.state, y.state);
        assert_eq!(x.result, y.result);
        assert_eq!(x.real.elapsed(), y.real.elapsed());
        assert_eq!(x.virtual_time.elapsed(), y.virtual_time.elapsed());
        assert_eq!(x.fixed.elapsed(), y.fixed.elapsed());
        assert_eq!(x.fixed.overstep(), y.fixed.overstep());
        assert_eq!(x.generic.elapsed(), y.generic.elapsed());
        assert_eq!(
            serde_json::to_value(x.snapshot).unwrap(),
            serde_json::to_value(y.snapshot).unwrap()
        );
    }

    #[test]
    fn session_bootstrap_matches_the_full_first_frame() {
        fn messages<M: Message + Copy>(world: &World) -> Vec<M> {
            let messages = world.resource::<Messages<M>>();
            messages.get_cursor().read(messages).copied().collect()
        }
        fn assert_session(fast: &mut Simulator, reference: &mut Simulator) {
            assert_eq!(fast.observe(), reference.observe());
            compare(fast, reference);
            let (a, b) = (fast.app.world_mut(), reference.app.world_mut());
            assert_eq!(
                a.resource::<MessageRegistry>().should_update,
                b.resource::<MessageRegistry>().should_update
            );
            assert_eq!(messages::<SessionAction>(a), messages::<SessionAction>(b));
            assert_eq!(
                messages::<StateTransitionEvent<GameState>>(a),
                messages::<StateTransitionEvent<GameState>>(b)
            );
            let ids = |world: &mut World| {
                world
                    .query_filtered::<Entity, With<commands::ObjectId>>()
                    .iter(world)
                    .collect::<Vec<_>>()
            };
            assert_eq!(ids(a), ids(b));
        }
        for map in CityMap::ALL {
            for mode in [
                GameMode::Normal,
                GameMode::Extreme,
                GameMode::Creative,
                GameMode::Endless,
            ] {
                let seed = map.index() as u64 + 41;
                let start = SessionStart { seed, map, mode };
                let mut app = Simulator::session_app(start);
                app.update();
                let mut reference = Simulator::initialized(start, app);
                let mut fast = Simulator::with_map_mode(seed, map, mode);
                assert_session(&mut fast, &mut reference);
                for sim in [&mut fast, &mut reference] {
                    connect(sim);
                    sim.app.update();
                    commands::sync_object_ids(sim.app.world_mut());
                    sim.advance_ticks(3);
                }
                assert_session(&mut fast, &mut reference);
            }
        }
    }
    #[test]
    fn fixed_advances_match_bevy_frames_including_hidden_checkpoint_state() {
        let mut fast = Simulator::new(42);
        let mut reference = Simulator::new(42);
        for sim in [&mut fast, &mut reference] {
            connect(sim);
        }
        for amount in [1, 24, 149, 0, 413, 677] {
            let actual = fast.advance_ticks(amount);
            for _ in 0..amount {
                reference.app.update();
                let world = reference.app.world_mut();
                world.run_schedule(StateTransition);
                commands::sync_object_ids(world);
            }
            let tick = reference.tick();
            let uncached =
                crate::application::agent::observe_world(reference.app.world_mut(), tick);
            assert_eq!(actual.observation, uncached);
            compare(&mut fast, &mut reference);
        }
    }

    #[test]
    fn transit_preserves_the_last_efficiency_sample_at_defeat() {
        use crate::game::{modes::Efficiency, passengers::Passenger, stations::Shape};
        let mut fast = Simulator::new(42);
        let mut reference = Simulator::new(42);
        for sim in [&mut fast, &mut reference] {
            let world = sim.app.world_mut();
            let mut platforms = world.query::<(&mut StationQueue, &mut Overcrowding)>();
            let (mut queue, mut pressure) = platforms.iter_mut(world).next().unwrap();
            queue.passengers.extend([Passenger::new(Shape::Square); 12]);
            pressure.seconds = 46.5;
        }
        let result = fast.advance_ticks(120);
        assert!(result.observation.terminal);
        for _ in 0..result.executed_ticks {
            reference.advance_ticks(1);
        }
        assert_eq!(result.observation, reference.observe());
        assert_eq!(
            fast.app.world().resource::<Efficiency>().now,
            reference.app.world().resource::<Efficiency>().now
        );
        assert_eq!(
            serde_json::to_value(fast.exact_checkpoint().snapshot).unwrap(),
            serde_json::to_value(reference.exact_checkpoint().snapshot).unwrap()
        );
    }

    fn compare_transit(fast: &mut Simulator, reference: &mut Simulator, amount: u64) {
        let actual = fast.advance_ticks(amount);
        for _ in 0..amount {
            assert_eq!(reference.advance_ticks(1).executed_ticks, 1);
        }
        assert_eq!(actual.observation, reference.observe());
        assert_eq!(
            serde_json::to_value(fast.exact_checkpoint().snapshot).unwrap(),
            serde_json::to_value(reference.exact_checkpoint().snapshot).unwrap()
        );
    }

    #[test]
    fn transit_windows_match_single_ticks_through_traffic_and_day_changes() {
        let mut fast = Simulator::new(6501241);
        let mut reference = Simulator::new(6501241);
        for sim in [&mut fast, &mut reference] {
            connect(sim);
            sim.advance_ticks(1);
            for fraction in [0.2, 0.8] {
                let outcome = sim.apply_plan(&ActionPlan {
                    actions: vec![GameCommand::DeployTrainAt {
                        line: 0,
                        from: 2,
                        to: 3,
                        fraction,
                    }],
                });
                assert!(outcome.accepted, "{:?}", outcome.reason);
            }
        }
        for amount in [47, 111, 301, 921, 1200, 1200, 1200] {
            compare_transit(&mut fast, &mut reference, amount);
        }
    }

    #[test]
    fn transit_matches_single_ticks_during_placement_and_line_retirement() {
        let mut fast = Simulator::new(42);
        let mut reference = Simulator::new(42);
        for sim in [&mut fast, &mut reference] {
            connect(sim);
            sim.advance_ticks(200);
            let outcome = sim.apply_plan(&ActionPlan {
                actions: vec![GameCommand::DeployTrainAt {
                    line: 0,
                    from: 2,
                    to: 3,
                    fraction: 0.45,
                }],
            });
            assert!(outcome.accepted, "{:?}", outcome.reason);
        }
        compare_transit(&mut fast, &mut reference, 16);
        compare_transit(&mut fast, &mut reference, 59);
        for sim in [&mut fast, &mut reference] {
            close_line(sim);
        }
        compare_transit(&mut fast, &mut reference, 80);
        compare_transit(&mut fast, &mut reference, 600);
        assert!(fast.observe().trains.is_empty());
    }

    fn close_line(sim: &mut Simulator) {
        let outcome = sim.apply_plan(&ActionPlan {
            actions: vec![GameCommand::SetLine {
                line: 0,
                stops: vec![],
                closed: false,
            }],
        });
        assert!(outcome.accepted);
    }

    #[test]
    fn transit_preserves_each_unload_pulse_before_returning_stock() {
        use crate::game::{passengers::Onboard, stations::Station};
        let mut fast = Simulator::new(42);
        let mut reference = Simulator::new(42);
        for sim in [&mut fast, &mut reference] {
            connect(sim);
            sim.advance_ticks(1);
            let world = sim.app.world_mut();
            let leg = world.query::<&RailLeg>().single(world).unwrap();
            let destination = world.get::<Station>(leg.from).unwrap().shape;
            let mut train = world.query::<&mut Onboard>();
            train.single_mut(world).unwrap().passengers =
                vec![Passenger::new(destination), Passenger::new(Shape::Star)];
            world.resource_mut::<PassengerStats>().generated += 2;
            close_line(sim);
        }
        for amount in [17, 19, 21] {
            compare_transit(&mut fast, &mut reference, amount);
        }
        let end = fast.observe();
        assert!(end.trains.is_empty());
        assert_eq!(end.score, 1);
    }

    #[test]
    fn an_in_memory_checkpoint_replays_a_moving_simulation_exactly() {
        let mut simulator = Simulator::new(42);
        connect(&mut simulator);
        simulator.advance_ticks(137);
        let checkpoint = simulator.exact_checkpoint();
        let before = simulator.observe();
        let critic = simulator.training_entities();
        let expected = simulator.advance_ticks(900).observation;
        simulator.restore(&checkpoint);
        assert_eq!(simulator.observe(), before);
        assert_eq!(simulator.training_entities(), critic);
        assert_eq!(simulator.advance_ticks(900).observation, expected);
    }
    #[test]
    fn exact_forks_preserve_future_entity_generations_after_repeated_despawns() {
        use crate::game::stations::Station;

        // Both stations and trains come from Bevy's shared entity allocator.
        // Cycle past its free-list buffer, then compare future IDs across two forks.
        fn churn(simulator: &mut Simulator, count: usize) -> Vec<Entity> {
            let world = simulator.app.world_mut();
            (0..count)
                .map(|_| {
                    let id = world
                        .spawn(Station {
                            shape: Shape::Circle,
                            position: Vec2::ZERO,
                        })
                        .id();
                    assert!(world.despawn(id));
                    id
                })
                .collect()
        }

        let mut live = Simulator::with_map_mode(47, CityMap::Lisbon, GameMode::Endless);
        churn(&mut live, 160);
        let first = live.exact_checkpoint();
        let expected = churn(&mut live, 180);
        let mut branch = Simulator::new(11);
        branch.restore(&first);
        assert_eq!(churn(&mut branch, 180), expected);
        let second = branch.exact_checkpoint();
        let expected = churn(&mut live, 160);
        branch.restore(&second);
        assert_eq!(churn(&mut branch, 160), expected);
        assert_eq!(branch.observe(), live.observe());
    }

    #[test]
    fn local_and_parallel_fixed_executors_produce_the_same_moving_city() {
        use bevy::ecs::schedule::ScheduleLabel;
        let mut local = Simulator::new(42);
        let mut parallel = Simulator::new(42);
        for label in [
            First.intern(),
            PreUpdate.intern(),
            StateTransition.intern(),
            FixedUpdate.intern(),
            Update.intern(),
            PostUpdate.intern(),
            Last.intern(),
        ] {
            parallel.app.edit_schedule(label, |schedule| {
                schedule.set_executor(bevy::ecs::schedule::MultiThreadedExecutor::default());
            });
        }
        connect(&mut local);
        connect(&mut parallel);
        for _ in 0..5 {
            let actual = local.advance_ticks(360);
            let expected = parallel.advance_ticks(360);
            assert_eq!(actual.executed_ticks, expected.executed_ticks);
            assert_eq!(actual.reward, expected.reward);
            assert_eq!(actual.observation, expected.observation);
        }
    }
    #[test]
    fn weekly_choice_is_private_until_receipt_and_headless_play_can_take_the_reward() {
        let mut simulator = Simulator::new(42);
        simulator
            .app
            .world_mut()
            .resource_mut::<crate::game::state::GameClock>()
            .elapsed = crate::game::progression::WEEK_SECONDS;
        let reached = simulator.advance_ticks(10);
        assert_eq!(reached.executed_ticks, 1);
        assert_eq!(reached.observation.upgrade_offers.len(), 2);
        simulator
            .app
            .world_mut()
            .resource_mut::<WeeklyProgress>()
            .locomotive_pending = true;
        let plan = ActionPlan {
            actions: vec![GameCommand::ChooseUpgrade { index: 0 }],
        };
        assert!(simulator.observe().upgrade_offers.is_empty());
        assert!(!simulator.apply_plan(&plan).accepted);
        simulator
            .app
            .world_mut()
            .write_message(SessionAction::AcknowledgeLocomotive);
        simulator.app.update();
        assert_eq!(
            simulator.observe().upgrade_offers,
            reached.observation.upgrade_offers
        );
        assert!(simulator.apply_plan(&plan).accepted);
        assert_eq!(simulator.advance_ticks(1).executed_ticks, 1);
    }
    #[test]
    fn checkpoint_restores_an_upgrade_without_advancing_time() {
        let mut simulator = Simulator::new(42);
        simulator
            .app
            .world_mut()
            .resource_mut::<WeeklyProgress>()
            .offers = Some([Upgrade::Carriage, Upgrade::Tunnels]);
        simulator
            .app
            .world_mut()
            .insert_resource(State::new(GameState::Upgrade));
        let expected = simulator.observe();
        let checkpoint = simulator.exact_checkpoint();
        let outcome = simulator.apply_plan(&ActionPlan {
            actions: vec![GameCommand::ChooseUpgrade { index: 0 }],
        });
        assert!(outcome.accepted);
        simulator.restore(&checkpoint);
        assert_eq!(simulator.observe(), expected);
        assert_eq!(simulator.advance_ticks(10).executed_ticks, 0);
    }
    #[test]
    fn a_terminal_checkpoint_restores_the_visible_defeat() {
        let mut simulator = Simulator::new(42);
        let world = simulator.app.world_mut();
        let station = world
            .query_filtered::<Entity, With<crate::game::stations::Station>>()
            .iter(world)
            .next()
            .unwrap();
        world
            .get_mut::<StationQueue>(station)
            .unwrap()
            .passengers
            .extend([Passenger::new(Shape::Square); 20]);
        world.get_mut::<Overcrowding>(station).unwrap().seconds = 46.999;
        assert!(simulator.advance_ticks(1).terminal);
        let expected = simulator.observe();
        let checkpoint = simulator.exact_checkpoint();
        simulator = Simulator::new(7);
        simulator.restore(&checkpoint);
        assert_eq!(simulator.observe(), expected);
        assert_eq!(simulator.advance_ticks(100).executed_ticks, 0);
    }
    #[test]
    fn creative_scenario_retains_unlimited_stock_with_unobserved_allocations() {
        use crate::application::agent::ScenarioFactory;
        use crate::game::{creative::UNLIMITED, fleet::Fleet, terrain::TunnelBudget};
        let mut observation =
            Simulator::with_map_mode(42, CityMap::Lagos, GameMode::Creative).observe();
        observation.lines[0].stops = vec![observation.stations[0].id, 99];
        // One locomotive is out of sight. The real track uses no tunnels, but
        // an independently sampled offscreen endpoint can lie across the water.
        observation.stock.locomotives = UNLIMITED - 1;
        for seed in [7, 42, 73] {
            let mut scenario = ScenarioFactory::from_public(&observation, seed).unwrap();
            assert_eq!(
                scenario.app.world().resource::<Fleet>().locomotives,
                UNLIMITED
            );
            assert_eq!(
                scenario.app.world().resource::<TunnelBudget>().total,
                UNLIMITED
            );
            assert_eq!(scenario.advance_ticks(1).executed_ticks, 1);
        }
    }

    #[test]
    fn public_scenario_preserves_shared_offscreen_stops_and_loop_topology() {
        use crate::application::agent::ScenarioFactory;
        use crate::game::{commands::entity_for, network::Network, stations::Station};
        let mut live = Simulator::with_map_mode(42, CityMap::Lagos, GameMode::Creative);
        let ids: Vec<_> = live.observe().stations.iter().map(|s| s.id).collect();
        let world = live.app.world_mut();
        let stops: Vec<_> = ids
            .iter()
            .map(|id| entity_for(world, *id).unwrap())
            .collect();
        world.get_mut::<Station>(stops[1]).unwrap().position.x = -800.;
        let mut network = world.resource_mut::<Network>();
        network.lines[0].stops = stops.clone();
        network.lines[0].closed = true;
        network.lines[1].stops = stops[..2].to_vec();

        let observed = live.observe();
        assert!(!observed.stations.iter().any(|s| s.id == ids[1]));
        let mut scenario = ScenarioFactory::from_public(&observed, 7).unwrap();
        let projected = scenario.observe();
        assert_eq!(projected.lines, observed.lines);
        assert_eq!(projected.stations, observed.stations);
        assert_eq!(projected.stock, observed.stock);
        let network = scenario.app.world().resource::<Network>();
        assert_eq!(network.lines[0].stops[1], network.lines[1].stops[1]);
        let checkpoint = scenario.exact_checkpoint();
        let next = scenario.advance_ticks(1).observation;
        scenario.restore(&checkpoint);
        assert_eq!(scenario.advance_ticks(1).observation, next);
    }

    #[test]
    fn an_offscreen_defeat_cannot_advance_without_a_visible_station() {
        use crate::application::agent::ScenarioFactory;
        let mut observation = Simulator::new(42).observe();
        observation.stations.clear();
        observation.terminal = true;
        observation.tick = 120;
        let mut scenario = ScenarioFactory::from_public(&observation, 7).unwrap();
        let result = scenario.advance_ticks(60);
        assert!(result.terminal);
        assert_eq!(result.executed_ticks, 0);
        assert_eq!(result.observation.tick, 120);
    }

    #[test]
    fn a_scenario_stops_at_the_last_representable_tick() {
        use crate::application::agent::ScenarioFactory;
        let mut observation = Simulator::new(42).observe();
        observation.tick = u64::MAX - 1;
        let mut scenario = ScenarioFactory::from_public(&observation, 7).unwrap();
        let result = scenario.advance_ticks(2);
        assert!(result.truncated);
        assert_eq!(result.executed_ticks, 1);
        assert_eq!(result.observation.tick, u64::MAX);
    }

    #[test]
    fn scenario_preflight_checks_offer_names_city_line_limits_and_finite_geometry() {
        use crate::application::agent::ScenarioFactory;
        let original = Simulator::with_map_mode(42, CityMap::Lisbon, GameMode::Normal).observe();
        let mut obs = original.clone();
        obs.upgrade_offers = vec!["Carriage".into(), "Unknown".into()];
        assert!(ScenarioFactory::validate_public(&obs).is_err());
        let mut obs = original.clone();
        obs.stock.unlocked_lines = CityMap::Lisbon.rules().maximum_lines + 1;
        assert!(ScenarioFactory::validate_public(&obs).is_err());
        let mut obs = original;
        obs.stations[0].x = f32::MAX;
        assert!(ScenarioFactory::validate_public(&obs).is_err());
    }

    #[test]
    fn endless_scenario_counts_only_deliveries_after_reconstruction() {
        use crate::application::agent::ScenarioFactory;
        use crate::game::modes::Efficiency;
        let mut observation =
            Simulator::with_map_mode(42, CityMap::London, GameMode::Endless).observe();
        observation.score = 100;
        observation.elapsed_seconds = 400.;
        observation.tick = 24_000;
        let mut scenario = ScenarioFactory::from_public(&observation, 7).unwrap();

        let next = scenario.advance_ticks(1).observation;
        assert_eq!(next.score, observation.score);
        assert!(next.upgrade_offers.is_empty());
        assert_eq!(next.stock, observation.stock);
        assert_eq!(scenario.app.world().resource::<Efficiency>().per_day(), 0.);

        let mut stats = scenario.app.world_mut().resource_mut::<PassengerStats>();
        stats.generated += 1;
        stats.delivered += 1;
        assert!(
            scenario
                .advance_ticks(1)
                .observation
                .upgrade_offers
                .is_empty()
        );
        assert_eq!(scenario.app.world().resource::<Efficiency>().per_day(), 1.);
    }

    #[test]
    fn a_reconstructed_deleted_line_keeps_its_last_train_until_unloading() {
        use crate::application::agent::ScenarioFactory;
        let mut live = Simulator::new(42);
        connect(&mut live);
        live.advance_ticks(200);
        let outcome = live.apply_plan(&ActionPlan {
            actions: vec![GameCommand::SetLine {
                line: 0,
                stops: Vec::new(),
                closed: false,
            }],
        });
        assert!(outcome.accepted);
        let observed = live.observe();
        assert_eq!(observed.trains.len(), 1);
        for hide_stations in [false, true] {
            let mut input = observed.clone();
            if hide_stations {
                input.stations.clear();
            }
            let mut scenario = ScenarioFactory::from_public(&input, 11).unwrap();
            let rebuilt = scenario.observe();
            assert_eq!(rebuilt.stations.len(), input.stations.len());
            assert_eq!(rebuilt.trains, input.trains);
            assert_eq!(rebuilt.stock, input.stock);
            assert_eq!(scenario.advance_ticks(1).executed_ticks, 1);
        }
    }

    #[test]
    fn public_scenario_preserves_passengers_in_each_train_unit() {
        let mut simulator = Simulator::new(42);
        connect(&mut simulator);
        simulator.advance_ticks(50);
        let mut public = simulator.observe();
        // Keep every seat in view and outside station occlusion.
        for (station, (x, y)) in
            public
                .stations
                .iter_mut()
                .zip([(-300., 0.), (300., 0.), (0., 200.)])
        {
            station.x = x;
            station.y = y;
        }
        let train = &mut public.trains[0];
        train.x = 0.;
        train.y = 12.;
        train.angle = 0.;
        train.carriages = 2;
        let seats = vec![
            vec![],
            vec![Shape::Triangle, Shape::Square],
            vec![Shape::Circle],
        ];
        train.passengers = seats.clone();
        let id = train.id;
        let mut rebuilt = super::super::ScenarioFactory::from_public(&public, 909).unwrap();
        let before = rebuilt.observe();
        let checkpoint = rebuilt.exact_checkpoint();
        rebuilt.advance_ticks(1);
        rebuilt.restore(&checkpoint);
        assert_eq!(
            rebuilt.observe(),
            before,
            "restore the unstepped sensor pose"
        );
        let train = rebuilt
            .observe()
            .trains
            .into_iter()
            .find(|t| t.id == id)
            .unwrap();
        assert_eq!(train.passengers, seats);
    }
    #[test]
    fn hidden_counterparts_produce_the_same_public_scenarios() {
        let mut simulator = Simulator::new(42);
        connect(&mut simulator);
        simulator.advance_ticks(50);
        let world = simulator.app.world_mut();
        for mut pressure in world.query::<&mut Overcrowding>().iter_mut(world) {
            pressure.seconds = 45.1;
        }
        let public = simulator.observe();
        let world = simulator.app.world_mut();
        world.insert_resource(PassengerDemand::seeded(9999));
        world.insert_resource(CityGenerator::seeded(8888));
        for mut pressure in world.query::<&mut Overcrowding>().iter_mut(world) {
            pressure.seconds = 46.8;
        }
        for mut queue in world.query::<&mut StationQueue>().iter_mut(world) {
            for passenger in &mut queue.passengers {
                passenger.waiting = 100.;
                passenger.distance = 20.;
                passenger.transfers = 9;
            }
        }
        assert_eq!(simulator.observe(), public);
        let mut first = super::super::ScenarioFactory::from_public(&public, 909).unwrap();
        let mut second =
            super::super::ScenarioFactory::from_public(&simulator.observe(), 909).unwrap();
        assert_eq!(
            first.advance_ticks(90).observation,
            second.advance_ticks(90).observation
        );
    }
    #[test]
    fn revision_ignores_visible_traffic_but_changes_on_edits() {
        let mut simulator = Simulator::new(42);
        let before = simulator.observe().revision;
        let world = simulator.app.world_mut();
        let station = world
            .query_filtered::<Entity, With<crate::game::stations::Station>>()
            .iter(world)
            .next()
            .unwrap();
        world
            .get_mut::<StationQueue>(station)
            .unwrap()
            .passengers
            .push_back(Passenger::new(Shape::Square));
        assert_eq!(simulator.observe().revision, before);
        connect(&mut simulator);
        assert_ne!(simulator.observe().revision, before);
    }

    #[test]
    fn queue_sensor_preserves_visible_fifo_without_leaking_hidden_overflow_counts_or_order() {
        use crate::application::{agent::PublicViewport, passenger_view::QUEUE_GLYPH_LIMIT};
        use crate::game::stations::Station;
        let mut simulator = Simulator::new(42);
        let world = simulator.app.world_mut();
        let station = world
            .query_filtered::<Entity, With<Station>>()
            .iter(world)
            .next()
            .unwrap();
        world.get_mut::<Station>(station).unwrap().position = Vec2::ZERO;
        let id = commands::object_id(world, station).unwrap();
        let original = std::iter::repeat_n(Passenger::new(Shape::Triangle), QUEUE_GLYPH_LIMIT)
            .chain(
                (0..4096 - QUEUE_GLYPH_LIMIT).map(|index| Passenger::new(Shape::BASIC[index % 3])),
            )
            .collect::<std::collections::VecDeque<_>>();
        world.get_mut::<StationQueue>(station).unwrap().passengers = original.clone();
        let checkpoint = simulator.exact_checkpoint();
        let observed = simulator
            .observe()
            .stations
            .into_iter()
            .find(|station| station.id == id)
            .unwrap()
            .queue;
        assert_eq!(observed.len(), QUEUE_GLYPH_LIMIT);
        assert!(observed.iter().all(|shape| *shape == Shape::Triangle));
        let queue = &mut simulator
            .app
            .world_mut()
            .get_mut::<StationQueue>(station)
            .unwrap()
            .passengers;
        let tail = queue.make_contiguous();
        tail[QUEUE_GLYPH_LIMIT..].reverse();
        assert_eq!(
            simulator
                .observe()
                .stations
                .into_iter()
                .find(|station| station.id == id)
                .unwrap()
                .queue,
            observed
        );
        simulator.restore(&checkpoint);
        let world = simulator.app.world_mut();
        let restored = commands::entity_for(world, id).unwrap();
        assert_eq!(
            world.get::<StationQueue>(restored).unwrap().passengers,
            original
        );
        world.insert_resource(PublicViewport {
            mobile: true,
            width: 100.,
            height: 100.,
        });
        let clipped = simulator
            .observe()
            .stations
            .into_iter()
            .find(|station| station.id == id)
            .unwrap()
            .queue;
        assert!(clipped.len() <= QUEUE_GLYPH_LIMIT);
    }

    #[test]
    fn opening_sensor_uses_the_same_london_projection_as_the_desktop_camera() {
        for seed in [42, 57001, 713] {
            let mut simulator = Simulator::new(seed);
            let positions = simulator
                .app
                .world_mut()
                .query::<&crate::game::stations::Station>()
                .iter(simulator.app.world())
                .map(|station| station.position)
                .collect::<Vec<_>>();
            assert_eq!(
                simulator.observe().stations.len(),
                positions.len(),
                "seed {seed}: {positions:?}"
            );
            assert_eq!(positions.len(), 3);
        }
    }
}

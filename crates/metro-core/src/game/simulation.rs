//! Fixed-step train motion. Rails and moving vehicles use the same sampled curve.
use crate::game::{
    fleet::{Fleet, RollingStock, TrainTrail},
    geometry::TrackPath,
    network::{Line, Network},
    passengers::Onboard,
    stations::Station,
    traffic::{RouteLengths, TrafficFrame, VehiclePosition},
};
use bevy::prelude::*;

mod stops;
mod transit;
pub use crate::game::motion::TrainMotion;
pub use transit::Transit;
pub const TRAIN_SPEED: f32 = crate::game::motion::MAX_SPEED;
pub const STATION_DWELL: f32 = crate::game::passengers::DEPARTURE_DELAY_SECONDS;

#[derive(Component, Debug, Clone, serde::Serialize, serde::Deserialize)]
#[require(
    Onboard,
    RollingStock,
    TrainTrail,
    TrainMotion,
    crate::game::passengers::PassengerStop
)]
pub struct Train {
    pub line: usize,
    /// Creation revision of the physical link this locomotive occupies.
    pub track_revision: u64,
    pub distance: f32,
    pub direction: i8,
    pub dwell: f32,
}

impl Train {
    /// Only the line that owns this locomotive can offer rides or assign it work.
    pub fn route<'a>(&self, network: &'a Network) -> Option<&'a Line> {
        network.lines.get(self.line).filter(|line| {
            self.track_revision >= network.generations[self.line] && line.stops.len() >= 2
        })
    }

    pub fn serves_leg(&self, network: &Network, leg: &RailLeg) -> bool {
        network.retains_link(self.line, leg.from, leg.to, self.track_revision)
    }
}

#[derive(Component, Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RailLeg {
    #[serde(with = "crate::game::serialization::entity")]
    pub from: Entity,
    #[serde(with = "crate::game::serialization::entity")]
    pub to: Entity,
    pub path: TrackPath,
}

#[derive(Component, Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RetiringTrain {
    pub redeploy: bool,
}

#[derive(Message, Debug)]
pub struct TrainArrived {
    pub train: Entity,
    pub station: Entity,
}

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SimulationSet {
    Create,
    Move,
}

#[derive(Resource, Default)]
struct VehicleTraffic {
    lengths: RouteLengths,
    frame: TrafficFrame,
}

pub struct SimulationPlugin;
impl Plugin for SimulationPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Fleet>()
            .init_resource::<VehicleTraffic>()
            .add_message::<TrainArrived>()
            .insert_resource(Time::<Fixed>::from_hz(60.0))
            .configure_sets(
                FixedUpdate,
                (SimulationSet::Create, SimulationSet::Move).chain(),
            )
            .add_systems(
                FixedUpdate,
                (sync_trains, assign_locomotives)
                    .chain()
                    .in_set(SimulationSet::Create)
                    .run_if(crate::game::state::simulation_running),
            )
            .add_systems(
                FixedUpdate,
                (stops::plan_stops, move_trains)
                    .chain()
                    .in_set(SimulationSet::Move)
                    .run_if(crate::game::state::simulation_running),
            );
    }
}

fn assign_locomotives(
    fleet: Res<Fleet>,
    mut trains: Query<(Entity, &mut TrainMotion), With<Train>>,
) {
    let mut used = 0;
    let mut unassigned = Vec::new();
    for (id, motion) in &trains {
        match motion.shinkansen {
            Some(true) => used += 1,
            None => unassigned.push(id),
            Some(false) => {}
        }
    }
    let mut available = fleet.shinkansens.saturating_sub(used);
    unassigned.sort_by_key(|e| e.to_bits());
    for id in unassigned {
        let (_, mut motion) = trains.get_mut(id).unwrap();
        motion.shinkansen = Some(available > 0);
        available = available.saturating_sub(1);
    }
}

/// Selects the next stop, reflecting at termini and wrapping on closed lines.
pub fn next_stop(line: &Line, current: Entity, direction: &mut i8) -> Option<Entity> {
    if line.stops.len() < 2 {
        return None;
    }
    let index = line.stops.iter().position(|e| *e == current)?;
    if !line.closed {
        if index == 0 {
            *direction = 1;
        }
        if index == line.stops.len() - 1 {
            *direction = -1;
        }
    }
    let next =
        (index as isize + isize::from(*direction)).rem_euclid(line.stops.len() as isize) as usize;
    Some(line.stops[next])
}

pub(crate) fn spawn_train(
    commands: &mut Commands,
    network: &Network,
    line: usize,
    assigned: usize,
    stations: &Query<&Station>,
    facilities: &Query<(), With<crate::game::interchanges::Interchange>>,
    arrivals: &mut MessageWriter<TrainArrived>,
) -> Option<Entity> {
    let target = crate::game::transfers::RailPlacement::for_line(network, line, assigned)?;
    let placed = target.resolve(
        network,
        |id| stations.get(id).ok().map(|station| station.position),
        |id| facilities.contains(id),
    )?;
    let train = commands.spawn(placed.into_bundle()).id();
    arrivals.write(TrainArrived {
        train,
        station: target.from,
    });
    Some(train)
}
fn sync_trains(
    mut commands: Commands,
    network: Res<Network>,
    stations: Query<&Station>,
    trains: Query<(&Train, Option<&crate::game::transfers::PendingTransfer>)>,
    mut arrivals: MessageWriter<TrainArrived>,
    stock: (
        ResMut<Fleet>,
        Option<Res<crate::game::fleet::StockReservations>>,
        Option<Res<crate::game::modes::ModeSelection>>,
    ),
    facilities: Query<(), With<crate::game::interchanges::Interchange>>,
) {
    let (mut fleet, held, mode) = stock;
    let mode = mode
        .as_ref()
        .map_or(crate::game::modes::GameMode::Normal, |mode| mode.active);
    let mut load = crate::game::allocation::LineLoad::default();
    let mut serviced = [false; crate::game::network::MAX_LINES];
    let mut used = held.as_ref().map_or(0, |d| d.locomotives);
    for (train, pending) in &trains {
        used += 1;
        if let Some(line) = load.count_train(&network, train, pending.copied()) {
            serviced[line] = true;
        }
    }
    for (index, line) in network.lines.iter().enumerate().take(network.unlocked) {
        if line.stops.len() < 2 {
            fleet.serviced.remove(&index);
            continue;
        }
        if serviced[index] {
            fleet.serviced.insert(index, network.generations[index]);
            continue;
        }
        if fleet.serviced.get(&index) == Some(&network.generations[index])
            || used >= fleet.locomotives
            || !load.allows(index, None, mode)
        {
            continue;
        }
        if spawn_train(
            &mut commands,
            &network,
            index,
            0,
            &stations,
            &facilities,
            &mut arrivals,
        )
        .is_some()
        {
            fleet.serviced.insert(index, network.generations[index]);
            used += 1;
            load.reserve(index);
        }
    }
}

type MovingVehicles<'w, 's, S = &'static crate::game::passengers::PassengerStop> = Query<
    'w,
    's,
    (
        Entity,
        &'static mut Train,
        &'static mut RailLeg,
        &'static mut Transform,
        &'static mut TrainTrail,
        &'static RollingStock,
        &'static mut Onboard,
        &'static mut TrainMotion,
        S,
    ),
>;

struct LegAdvance {
    distance: f32,
    speed: f32,
    elapsed: f32,
    reached_boundary: bool,
    blocked: bool,
}

fn advance_leg(
    train: &Train,
    leg: &RailLeg,
    motion: &TrainMotion,
    available: f32,
    remaining: f32,
) -> LegAdvance {
    let leg_remaining = (leg.path.length() - train.distance).max(0.);
    let blocked = available + 0.00001 < leg_remaining;
    // A queue can start beyond a station we will pass. Brake across
    // that boundary instead of discovering the obstacle one leg late.
    let limit = if motion.stop_at_next {
        leg_remaining.min(available)
    } else {
        available
    };
    let profile = crate::game::motion::Profile::with_vehicle(
        if limit.is_finite() {
            limit
        } else {
            leg_remaining
        },
        motion.speed,
        limit.is_finite(),
        motion.definition(),
    );
    let boundary = leg_remaining.min(limit);
    let until_boundary = profile.time_to_distance(boundary);
    let advance = profile.advance(remaining.min(until_boundary));
    // The last increment can round the f32 coordinate to the endpoint
    // a few microseconds before the analytic profile ends. Complete the
    // boundary in this same tick so platform service never sees the old
    // leg at its terminal. The correction is bounded by coordinate ULP.
    let reached_boundary = until_boundary <= remaining
        || (boundary == leg_remaining && train.distance + advance.distance >= leg.path.length());
    let distance = if reached_boundary {
        boundary
    } else {
        advance.distance
    };
    let speed = if reached_boundary && (blocked || motion.stop_at_next) {
        0.
    } else {
        advance.speed
    };
    LegAdvance {
        distance,
        speed,
        elapsed: advance.elapsed,
        reached_boundary,
        blocked,
    }
}

fn record_travel(
    travelled: f32,
    train: &Train,
    leg: &RailLeg,
    (transform, trail, stock): (&mut Transform, &mut TrainTrail, &RollingStock),
    onboard: &mut Onboard,
    stats: Option<&mut crate::game::passengers::PassengerStats>,
) {
    let (position, angle) = leg.path.sample(train.distance);
    transform.translation = position.extend(4.0);
    transform.rotation = Quat::from_rotation_z(angle);
    trail.record_for_carriages(travelled, position, angle, stock.carriages);
    if travelled > 0. {
        if !onboard.passengers.is_empty() {
            for passenger in &mut onboard.passengers {
                passenger.distance += travelled as f64;
            }
        }
        if let Some(stats) = stats {
            stats.train_distance += travelled as f64;
        }
    }
}

fn move_trains(
    mut commands: Commands,
    context: (
        Res<Time<Fixed>>,
        Res<Network>,
        Option<ResMut<crate::game::passengers::PassengerStats>>,
    ),
    stations: Query<Ref<Station>>,
    mut trains: MovingVehicles,
    mut arrivals: MessageWriter<TrainArrived>,
    facilities: Query<(), With<crate::game::interchanges::Interchange>>,
    mut traffic: ResMut<VehicleTraffic>,
) {
    let (time, network, mut stats) = context;
    let VehicleTraffic {
        lengths,
        frame: traffic,
    } = &mut *traffic;
    if network.is_changed() || stations.iter().any(|station| station.is_changed()) {
        lengths.clear();
    }
    traffic.0.clear();
    traffic
        .0
        .extend(trains.iter().map(|(entity, train, leg, _, _, stock, ..)| {
            VehiclePosition::new(entity, train, leg, stock)
        }));
    for (
        entity,
        mut train,
        mut leg,
        mut transform,
        mut trail,
        stock,
        mut onboard,
        mut motion,
        stop,
    ) in &mut trains
    {
        let follower = VehiclePosition::new(entity, &train, &leg, stock);
        let allowance = traffic.allowance(
            &follower,
            &network,
            lengths,
            |entity| stations.get(entity).ok().map(|station| station.position),
            motion.definition().braking_distance(motion.speed)
                + motion.max_speed() * time.delta_secs(),
        );
        let mut travelled = 0.0;
        let mut remaining = time.delta_secs();
        // The logical origin cycle precedes physical movement, even when the
        // requested geometric coordinate is the destination platform.
        if motion.placement_departure_pending {
            if train.dwell + 1e-6 >= remaining {
                train.dwell = (train.dwell - remaining).max(0.);
                continue;
            }
            remaining -= train.dwell;
            train.dwell = 0.;
            motion.placement_departure_pending = false;
        }
        let mut transitions = 0;
        // Preserve overshoot and dwell time, independent of frame rate.
        while remaining > 0.000001 {
            let route = train.route(&network);
            // A stopped train on a retired line empties this platform. A
            // moving one keeps its physical rail until the next platform.
            if (stop.holds_at(leg.from) || (route.is_none() && motion.speed <= 0.001))
                && train.distance <= 0.001
            {
                motion.speed = 0.;
                break;
            }
            if train.dwell > 0.0 {
                motion.speed = 0.;
                let consumed = remaining.min(train.dwell);
                train.dwell -= consumed;
                remaining -= consumed;
                if remaining <= 0.000001 {
                    break;
                }
            }
            // Large catch-up steps can cross an empty station in this loop.
            // Recheck mandatory turnarounds for the newly entered leg too.
            let mut direction = train.direction;
            if route
                .and_then(|line| next_stop(line, leg.to, &mut direction))
                .is_none()
                || direction != train.direction
            {
                motion.stop_at_next = true;
            }
            let available = (allowance - travelled).max(0.);
            let LegAdvance {
                distance,
                speed,
                elapsed,
                reached_boundary,
                blocked,
            } = advance_leg(&train, &leg, &motion, available, remaining);
            motion.speed = speed;
            train.distance += distance;
            travelled += distance;
            remaining -= elapsed;
            if !reached_boundary || blocked {
                break;
            }
            let stopping = motion.stop_at_next;
            let arrived = leg.to;
            if stopping {
                arrivals.write(TrainArrived {
                    train: entity,
                    station: arrived,
                });
            }
            let next = route.and_then(|line| next_stop(line, arrived, &mut train.direction));
            let Some(next) = next else {
                // A removed station cannot invent a new connecting rail or tunnel.
                // Unload here and let the empty vehicle be redeployed to the current route.
                commands
                    .entity(entity)
                    .insert(RetiringTrain { redeploy: true });
                train.distance = leg.path.length();
                train.dwell = STATION_DWELL;
                motion.speed = 0.;
                break;
            };
            let Some(path) =
                crate::game::tracks::path_for(&network, train.line, arrived, next, |entity| {
                    stations.get(entity).ok().map(|station| station.position)
                })
            else {
                break;
            };
            *leg = RailLeg {
                from: arrived,
                to: next,
                path,
            };
            train.track_revision = network
                .link_revision(train.line, arrived, next)
                .expect("next stop is connected");
            train.distance = 0.0;
            train.dwell = if !stopping {
                0.
            } else if facilities.contains(arrived) {
                crate::game::interchanges::INTERCHANGE_DWELL
            } else {
                STATION_DWELL
            };
            motion.stop_at_next = false;
            if stopping && stats.is_some() {
                break;
            }
            // Even a zero-length creative circuit must yield to the next tick.
            transitions += 1;
            if transitions > network.lines[train.line].stops.len() * 2 {
                break;
            }
        }
        record_travel(
            travelled,
            &train,
            &leg,
            (&mut transform, &mut trail, stock),
            onboard.bypass_change_detection(),
            stats.as_deref_mut(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::state::GameState;
    use crate::game::stations::Shape;
    use std::time::Duration;

    fn fixture(closed: bool) -> (App, [Entity; 3]) {
        let mut app = App::new();
        app.init_resource::<Fleet>()
            .init_resource::<VehicleTraffic>()
            .init_resource::<Network>()
            .add_message::<TrainArrived>()
            .init_resource::<Time<Fixed>>();
        let ids = [Vec2::ZERO, Vec2::new(130.0, 0.0), Vec2::new(130.0, 130.0)].map(|p| {
            app.world_mut()
                .spawn(Station {
                    shape: Shape::Circle,
                    position: p,
                })
                .id()
        });
        app.world_mut().resource_mut::<Network>().lines[0] = Line {
            stops: ids.to_vec(),
            closed,
        };
        app.add_systems(
            Update,
            (sync_trains, stops::plan_stops, move_trains).chain(),
        );
        (app, ids)
    }
    fn step(app: &mut App, dt: f32) {
        app.world_mut()
            .resource_mut::<Time<Fixed>>()
            .advance_by(Duration::from_secs_f32(dt));
        app.update();
    }
    fn vehicle(app: &mut App) -> (f32, Entity, Entity, i8, Vec2) {
        let world = app.world_mut();
        let mut q = world.query::<(&Train, &RailLeg, &Transform)>();
        let (t, l, p) = q.single(world).unwrap();
        (
            t.distance,
            l.from,
            l.to,
            t.direction,
            p.translation.truncate(),
        )
    }
    #[test]
    fn trains_accelerate_pass_empty_stations_and_brake_at_the_terminal() {
        let (mut app, ids) = fixture(false);
        step(&mut app, STATION_DWELL);
        assert!(vehicle(&mut app).0.abs() < 0.001);
        step(&mut app, 1.0);
        assert!((vehicle(&mut app).0 - 13.75).abs() < 0.001);
        for _ in 0..500 {
            if vehicle(&mut app).1 == ids[1] {
                break;
            }
            step(&mut app, 0.01);
        }
        assert_eq!(vehicle(&mut app).1, ids[1]);
        for _ in 0..500 {
            if vehicle(&mut app).1 == ids[2] {
                break;
            }
            step(&mut app, 0.01);
        }
        let (_, from, to, direction, _) = vehicle(&mut app);
        assert_eq!((from, to, direction), (ids[2], ids[1], -1));
    }
    #[test]
    fn closed_lines_wrap_without_reversing() {
        let (mut app, ids) = fixture(true);
        for _ in 0..1000 {
            step(&mut app, 0.01);
            if vehicle(&mut app).1 == ids[2] {
                break;
            }
        }
        let (_, from, to, direction, _) = vehicle(&mut app);
        assert_eq!((from, to, direction), (ids[2], ids[0], 1));
    }
    #[test]
    fn substeps_and_large_steps_produce_same_result() {
        let (mut a, _) = fixture(false);
        let (mut b, _) = fixture(false);
        step(&mut a, 8.75);
        for _ in 0..525 {
            step(&mut b, 1.0 / 60.0);
        }
        let va = vehicle(&mut a);
        let vb = vehicle(&mut b);
        // Repeated f32 integration may differ by less than 0.02 map units
        // (under 0.07 pixels even at the closest London camera).
        assert!(va.4.distance(vb.4) < 0.02, "{va:?} != {vb:?}");
        assert_eq!(va.3, vb.3);
    }
    #[test]
    fn deleting_line_finishes_the_occupied_leg_before_retirement() {
        let (mut app, _) = fixture(false);
        step(&mut app, 1.0);
        app.world_mut().resource_mut::<Network>().lines[0] = Line::default();
        step(&mut app, 0.01);
        assert!(vehicle(&mut app).0 > 0.0);
        for _ in 0..600 {
            step(&mut app, 0.01);
            if app
                .world_mut()
                .query::<&RetiringTrain>()
                .iter(app.world())
                .count()
                > 0
            {
                break;
            }
        }
        let world = app.world_mut();
        let mut query = world.query::<(&Train, &RailLeg)>();
        let (train, leg) = query.single(world).unwrap();
        assert_eq!(train.distance, leg.path.length());
        assert!(train.dwell > 0.0);
    }
    #[test]
    fn editing_a_line_keeps_the_current_leg_until_arrival() {
        let (mut app, ids) = fixture(false);
        step(&mut app, STATION_DWELL + 1.0);
        app.world_mut().resource_mut::<Network>().lines[0].stops = vec![ids[0], ids[2]];
        let before = vehicle(&mut app).4;
        step(&mut app, 0.1);
        let v = vehicle(&mut app);
        assert!((v.4.distance(before) - 2.8875).abs() < 0.001);
        assert_eq!(v.2, ids[1]);
        for _ in 0..600 {
            step(&mut app, 0.01);
            if app
                .world_mut()
                .query::<&RetiringTrain>()
                .iter(app.world())
                .count()
                > 0
            {
                break;
            }
        }
        assert!(
            vehicle(&mut app)
                .4
                .distance(app.world().get::<Station>(ids[1]).unwrap().position)
                < 0.001
        );
    }
    #[test]
    fn paused_state_stops_the_actual_fixed_schedule() {
        use crate::game::state::GameStatePlugin;
        use bevy::time::TimeUpdateStrategy;
        let mut app = App::new();
        app.add_plugins((
            crate::test_support::minimal_plugins(),
            bevy::state::app::StatesPlugin,
            GameStatePlugin,
            SimulationPlugin,
        ))
        .init_resource::<Network>()
        .insert_state(GameState::Playing)
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1.0 / 60.0,
        )));
        let ids = [Vec2::ZERO, Vec2::new(300.0, 0.0)].map(|position| {
            app.world_mut()
                .spawn(Station {
                    shape: Shape::Circle,
                    position,
                })
                .id()
        });
        app.world_mut().resource_mut::<Network>().lines[0].stops = ids.to_vec();
        for _ in 0..100 {
            app.update();
        }
        assert!(vehicle(&mut app).0 > 0.0);
        app.world_mut()
            .resource_mut::<NextState<GameState>>()
            .set(GameState::Paused);
        app.update();
        let before = vehicle(&mut app).4;
        for _ in 0..100 {
            app.update();
        }
        assert_eq!(before, vehicle(&mut app).4);
        app.world_mut()
            .resource_mut::<NextState<GameState>>()
            .set(GameState::Playing);
        for _ in 0..10 {
            app.update();
        }
        assert!(before.distance(vehicle(&mut app).4) > 1.0);
    }
    #[test]
    fn train_follows_the_rounded_corner_instead_of_cutting_across_it() {
        let (mut app, ids) = fixture(false);
        app.world_mut().get_mut::<Station>(ids[1]).unwrap().position = Vec2::new(300.0, 120.0);
        let expected = TrackPath::between(Vec2::ZERO, Vec2::new(300.0, 120.0));
        let distance = expected.points()[0].distance(expected.points()[1]) + 5.0;
        step(
            &mut app,
            STATION_DWELL
                + crate::game::motion::Profile::new(expected.length(), 0., false)
                    .time_to_distance(distance),
        );
        assert!(vehicle(&mut app).4.distance(expected.sample(distance).0) < 0.001);
        let world = app.world_mut();
        let mut query = world.query_filtered::<&Transform, With<Train>>();
        let angle = query
            .single(world)
            .unwrap()
            .rotation
            .to_euler(EulerRot::XYZ)
            .2;
        assert!(angle > 0.0 && angle < std::f32::consts::FRAC_PI_4);
    }
}

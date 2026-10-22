//! Fixed-step train motion. Rails and moving vehicles use the same sampled curve.
use crate::game::{
    fleet::{Fleet, RollingStock, TrainTrail},
    geometry::TrackPath,
    network::{Line, Network},
    passengers::Onboard,
    stations::Station,
};
use bevy::prelude::*;

pub const TRAIN_SPEED: f32 = 65.0;
pub const STATION_DWELL: f32 = 0.65;

#[derive(Component, Debug, Clone, serde::Serialize, serde::Deserialize)]
#[require(Onboard, RollingStock, TrainTrail)]
pub struct Train {
    pub line: usize,
    pub distance: f32,
    pub direction: i8,
    pub dwell: f32,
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

pub struct SimulationPlugin;
impl Plugin for SimulationPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Fleet>()
            .add_message::<TrainArrived>()
            .insert_resource(Time::<Fixed>::from_hz(60.0))
            .configure_sets(
                FixedUpdate,
                (SimulationSet::Create, SimulationSet::Move).chain(),
            )
            .add_systems(
                FixedUpdate,
                sync_trains
                    .in_set(SimulationSet::Create)
                    .run_if(crate::game::state::simulation_running),
            )
            .add_systems(
                FixedUpdate,
                move_trains
                    .in_set(SimulationSet::Move)
                    .run_if(crate::game::state::simulation_running),
            );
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
    placement: (usize, usize, i8),
    stations: &Query<&Station>,
    dwell: f32,
) -> Option<Entity> {
    let (line, start, mut direction) = placement;
    let route = network.lines.get(line)?;
    let from = *route.stops.get(start)?;
    let to = next_stop(route, from, &mut direction)?;
    let a = stations.get(from).ok()?;
    let path = crate::game::tracks::path_for(network, line, from, to, |entity| {
        stations.get(entity).ok().map(|station| station.position)
    })?;
    let (_, angle) = path.sample(0.0);
    let mut trail = TrainTrail::default();
    trail.record(0.0, a.position, angle);
    Some(
        commands
            .spawn((
                Train {
                    line,
                    distance: 0.0,
                    direction,
                    dwell,
                },
                RailLeg { from, to, path },
                trail,
                Transform::from_translation(a.position.extend(4.0))
                    .with_rotation(Quat::from_rotation_z(angle)),
                Visibility::default(),
            ))
            .id(),
    )
}
fn sync_trains(
    mut commands: Commands,
    network: Res<Network>,
    stations: Query<&Station>,
    trains: Query<(
        Entity,
        &Train,
        Option<&crate::game::transfers::PendingTransfer>,
    )>,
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
    let mut load = crate::game::allocation::LineLoad::collect(
        trains
            .iter()
            .map(|(entity, train, pending)| (entity, train.line, pending.copied())),
        None,
    );
    let mut used = trains.iter().count() + held.as_ref().map_or(0, |d| d.locomotives);
    for (index, line) in network.lines.iter().enumerate().take(network.unlocked) {
        if line.stops.len() < 2 {
            fleet.serviced.remove(&index);
            continue;
        }
        if trains.iter().any(|(_, t, _)| t.line == index) {
            fleet.serviced.insert(index);
            continue;
        }
        if fleet.serviced.contains(&index)
            || used >= fleet.locomotives
            || !load.allows(index, None, mode)
        {
            continue;
        }
        if let Some(entity) = spawn_train(
            &mut commands,
            &network,
            (index, 0, 1),
            &stations,
            if facilities.contains(line.stops[0]) {
                crate::game::interchanges::INTERCHANGE_DWELL
            } else {
                STATION_DWELL
            },
        ) {
            arrivals.write(TrainArrived {
                train: entity,
                station: line.stops[0],
            });
            fleet.serviced.insert(index);
            used += 1;
            load.reserve(index);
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
    mut trains: Query<(
        Entity,
        &mut Train,
        &mut RailLeg,
        &mut Transform,
        &mut TrainTrail,
        &RollingStock,
        &mut Onboard,
    )>,
    mut arrivals: MessageWriter<TrainArrived>,
    facilities: Query<(), With<crate::game::interchanges::Interchange>>,
    mut lengths: Local<crate::game::traffic::RouteLengths>,
) {
    let (time, network, mut stats) = context;
    if network.is_changed() || stations.iter().any(|station| station.is_changed()) {
        lengths.clear();
    }
    let traffic = crate::game::traffic::TrafficFrame(
        trains
            .iter()
            .map(|(entity, train, leg, _, _, stock, _)| {
                crate::game::traffic::VehiclePosition::new(entity, train, leg, stock)
            })
            .collect(),
    );
    for (entity, mut train, mut leg, mut transform, mut trail, stock, mut onboard) in &mut trains {
        let follower = crate::game::traffic::VehiclePosition::new(entity, &train, &leg, stock);
        let allowance = traffic.allowance(
            &follower,
            &network,
            &mut lengths,
            |entity| stations.get(entity).ok().map(|station| station.position),
            TRAIN_SPEED * time.delta_secs(),
        );
        let mut travelled = 0.0;
        let mut remaining = time.delta_secs();
        // Preserve overshoot and dwell time, independent of frame rate.
        while remaining > 0.000001 {
            if train.dwell > 0.0 {
                let consumed = remaining.min(train.dwell);
                train.dwell -= consumed;
                remaining -= consumed;
                if remaining <= 0.000001 {
                    break;
                }
            }
            let available = (allowance - travelled).max(0.);
            let desired = (TRAIN_SPEED * remaining).min((leg.path.length - train.distance).max(0.));
            if available + 0.00001 < desired {
                train.distance += available;
                travelled += available;
                break;
            }
            let travel = (leg.path.length - train.distance).max(0.0) / TRAIN_SPEED;
            if travel > remaining {
                train.distance += TRAIN_SPEED * remaining;
                travelled += TRAIN_SPEED * remaining;
                break;
            }
            remaining -= travel;
            travelled += (leg.path.length - train.distance).max(0.0);
            let arrived = leg.to;
            arrivals.write(TrainArrived {
                train: entity,
                station: arrived,
            });
            let line = &network.lines[train.line];
            let next = next_stop(line, arrived, &mut train.direction);
            let Some(next) = next else {
                // A removed station cannot invent a new connecting rail or tunnel.
                // Unload here and let the empty vehicle be redeployed to the current route.
                commands
                    .entity(entity)
                    .insert(RetiringTrain { redeploy: true });
                train.distance = leg.path.length;
                train.dwell = STATION_DWELL;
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
            train.distance = 0.0;
            train.dwell = if facilities.contains(arrived) {
                crate::game::interchanges::INTERCHANGE_DWELL
            } else {
                STATION_DWELL
            };
        }
        let (position, angle) = leg.path.sample(train.distance);
        transform.translation = position.extend(4.0);
        transform.rotation = Quat::from_rotation_z(angle);
        trail.record(travelled, position, angle);
        if travelled > 0. {
            if !onboard.passengers.is_empty() {
                for passenger in &mut onboard.bypass_change_detection().passengers {
                    passenger.distance += travelled as f64;
                }
            }
            if let Some(stats) = stats.as_deref_mut() {
                stats.train_distance += travelled as f64;
            }
        }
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
        app.add_systems(Update, (sync_trains, move_trains).chain());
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
    fn trains_dwell_move_at_constant_speed_and_reverse_at_terminal() {
        let (mut app, ids) = fixture(false);
        step(&mut app, STATION_DWELL);
        assert!(vehicle(&mut app).0.abs() < 0.001);
        step(&mut app, 1.0);
        assert!((vehicle(&mut app).0 - TRAIN_SPEED).abs() < 0.001);
        step(&mut app, 1.0);
        assert_eq!(vehicle(&mut app).1, ids[1]);
        step(&mut app, STATION_DWELL + 2.0);
        let (_, from, to, direction, _) = vehicle(&mut app);
        assert_eq!((from, to, direction), (ids[2], ids[1], -1));
    }
    #[test]
    fn closed_lines_wrap_without_reversing() {
        let (mut app, ids) = fixture(true);
        step(&mut app, STATION_DWELL + 2.0);
        step(&mut app, STATION_DWELL + 2.0);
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
        assert!(va.4.distance(vb.4) < 0.01, "{va:?} != {vb:?}");
        assert_eq!(va.3, vb.3);
    }
    #[test]
    fn deleting_line_finishes_the_occupied_leg_before_retirement() {
        let (mut app, _) = fixture(false);
        step(&mut app, 1.0);
        app.world_mut().resource_mut::<Network>().lines[0] = Line::default();
        step(&mut app, 0.01);
        assert!(vehicle(&mut app).0 > 0.0);
        step(&mut app, 2.0);
        let world = app.world_mut();
        let mut query = world.query::<(&Train, &RailLeg)>();
        let (train, leg) = query.single(world).unwrap();
        assert_eq!(train.distance, leg.path.length);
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
        assert!((v.4.distance(before) - 6.5).abs() < 0.001);
        assert_eq!(v.2, ids[1]);
        step(&mut app, 0.9);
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
        let distance = expected.points[0].distance(expected.points[1]) + 5.0;
        step(&mut app, STATION_DWELL + distance / TRAIN_SPEED);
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

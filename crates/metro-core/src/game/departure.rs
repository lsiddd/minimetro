//! Current convoy release times for passenger forecasts; train physics stays in `traffic`.
use crate::game::{
    fleet::CARRIAGE_SPACING,
    motion::Profile,
    network::Network,
    simulation::next_stop,
    traffic::{HEADWAY, RouteLengths, TrafficFrame, VehiclePosition, distance_ahead},
};
use bevy::{
    ecs::entity::{EntityHashMap, EntityHashSet},
    prelude::*,
};
/// A dependency exists only while another composition currently blocks movement.
/// Traversing it includes the leader's body clearance and any intervening platform.
#[cfg(test)]
pub(crate) fn holds(
    frame: &TrafficFrame,
    network: &Network,
    position: impl Fn(Entity) -> Option<Vec2>,
    dwell: impl Fn(Entity) -> f32,
    speed: impl Fn(Entity) -> f32,
    station_dwell: impl Fn(Entity) -> f32,
) -> EntityHashMap<f32> {
    holds_with_profiles(
        frame,
        network,
        position,
        dwell,
        speed,
        |_| crate::game::motion::VehicleKind::Locomotive.definition(),
        station_dwell,
    )
}
#[cfg(test)]
pub(crate) fn holds_with_profiles(
    frame: &TrafficFrame,
    network: &Network,
    position: impl Fn(Entity) -> Option<Vec2>,
    dwell: impl Fn(Entity) -> f32,
    speed: impl Fn(Entity) -> f32,
    vehicle: impl Fn(Entity) -> crate::game::motion::VehicleDefinition,
    station_dwell: impl Fn(Entity) -> f32,
) -> EntityHashMap<f32> {
    holds_with_releases(
        frame,
        network,
        position,
        dwell,
        speed,
        vehicle,
        (station_dwell, |_| None),
    )
}

/// A withdrawn locomotive clears its old lane at its temporal unload event,
/// even when traffic ahead would otherwise prevent its departure indefinitely.
pub(crate) fn holds_with_releases(
    frame: &TrafficFrame,
    network: &Network,
    position: impl Fn(Entity) -> Option<Vec2>,
    dwell: impl Fn(Entity) -> f32,
    speed: impl Fn(Entity) -> f32,
    vehicle: impl Fn(Entity) -> crate::game::motion::VehicleDefinition,
    timing: (impl Fn(Entity) -> f32, impl Fn(Entity) -> Option<f32>),
) -> EntityHashMap<f32> {
    let (station_dwell, disappears_at) = timing;
    let mut dependencies: EntityHashMap<Vec<(Entity, f32)>> = EntityHashMap::new();
    let mut lengths = RouteLengths::default();
    let mut vehicles = frame.0.iter().collect::<Vec<_>>();
    vehicles.sort_by_key(|vehicle| vehicle.entity.to_bits());
    for follower in &vehicles {
        for leader in &vehicles {
            if leader.entity == follower.entity
                || leader.line != follower.line
                || leader.direction != follower.direction
            {
                continue;
            }
            let clearance = HEADWAY + leader.carriages as f32 * CARRIAGE_SPACING;
            let Some(gap) = distance_ahead(
                follower,
                leader,
                network,
                &mut lengths,
                &position,
                clearance + 0.001,
            ) else {
                continue;
            };
            if gap > clearance + 0.001 {
                continue;
            }
            let needed = (clearance - gap).max(0.) + 0.001;
            let time = clear_time(
                leader,
                needed,
                network,
                &mut lengths,
                &position,
                &station_dwell,
                (speed(leader.entity), vehicle(leader.entity)),
            );
            dependencies
                .entry(follower.entity)
                .or_default()
                .push((leader.entity, time));
        }
    }
    let mut memo = EntityHashMap::with_capacity(vehicles.len());
    let mut visiting = EntityHashSet::new();
    for vehicle in &vehicles {
        release(
            vehicle.entity,
            &dependencies,
            &dwell,
            &disappears_at,
            &mut visiting,
            &mut memo,
        );
    }
    memo
}
fn release(
    entity: Entity,
    dependencies: &EntityHashMap<Vec<(Entity, f32)>>,
    dwell: &impl Fn(Entity) -> f32,
    disappears_at: &impl Fn(Entity) -> Option<f32>,
    visiting: &mut EntityHashSet,
    memo: &mut EntityHashMap<f32>,
) -> f32 {
    if let Some(time) = memo.get(&entity) {
        return *time;
    }
    let Some(leaders) = dependencies.get(&entity) else {
        let release = dwell(entity).max(0.);
        memo.insert(entity, release);
        return release;
    };
    if !visiting.insert(entity) {
        return f32::INFINITY;
    }
    let mut time = dwell(entity).max(0.);
    for (leader, travel) in leaders {
        let release = release(*leader, dependencies, dwell, disappears_at, visiting, memo) + travel;
        time = time.max(release.min(disappears_at(*leader).unwrap_or(f32::INFINITY)));
    }
    visiting.remove(&entity);
    memo.insert(entity, time);
    time
}
fn clear_time(
    leader: &VehiclePosition,
    mut needed: f32,
    network: &Network,
    lengths: &mut RouteLengths,
    position: &impl Fn(Entity) -> Option<Vec2>,
    station_dwell: &impl Fn(Entity) -> f32,
    motion: (f32, crate::game::motion::VehicleDefinition),
) -> f32 {
    let (mut speed, vehicle) = motion;
    let Some(line) = network.lines.get(leader.line) else {
        return f32::INFINITY;
    };
    let mut current = leader.to;
    let mut remaining = (leader.length - leader.distance).max(0.);
    let mut direction = leader.direction;
    let mut time = 0.;
    for _ in 0..=line.stops.len() * 2 + 2 {
        let profile = Profile::with_vehicle(remaining, speed, true, vehicle);
        if needed <= remaining {
            return time + profile.time_to_distance(needed);
        }
        time += profile.duration();
        needed -= remaining;
        let Some(next) = next_stop(line, current, &mut direction) else {
            return time;
        };
        // Once the leader turns around it no longer shares the directional lane.
        if direction != leader.direction {
            return time;
        }
        time += station_dwell(current);
        speed = 0.;
        let Some(length) = lengths.length(network, leader.line, current, next, position) else {
            return f32::INFINITY;
        };
        remaining = length;
        current = next;
    }
    f32::INFINITY
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    fn fixture() -> (Network, HashMap<Entity, Vec2>, [Entity; 3]) {
        let ids = [1, 2, 3].map(Entity::from_bits);
        let points = HashMap::from([
            (ids[0], Vec2::ZERO),
            (ids[1], Vec2::new(130., 0.)),
            (ids[2], Vec2::new(260., 0.)),
        ]);
        let mut network = Network::default();
        network.lines[0].stops = ids.to_vec();
        (network, points, ids)
    }
    fn vehicle(entity: u64, from: Entity, to: Entity, distance: f32) -> VehiclePosition {
        VehiclePosition {
            entity: Entity::from_bits(entity),
            track_revision: 0,
            line: 0,
            direction: 1,
            from,
            to,
            distance,
            length: 130.,
            carriages: 0,
        }
    }
    #[test]
    fn withdrawal_releases_a_convoy_at_its_last_passenger_without_fake_body_clearance() {
        let (network, points, [a, b, _]) = fixture();
        let mut leader = vehicle(100, a, b, 0.);
        leader.carriages = 2;
        let follower = vehicle(101, a, b, 0.);
        let mut frame = TrafficFrame(vec![leader.clone(), follower.clone()]);
        let forecast = |frame: &TrafficFrame| {
            holds_with_releases(
                frame,
                &network,
                |id| points.get(&id).copied(),
                |id| if id == leader.entity { 2.5 } else { 0. },
                |_| 0.,
                |_| crate::game::motion::VehicleKind::Locomotive.definition(),
                (|_| 0.8, |id| (id == leader.entity).then_some(2.5)),
            )
        };
        let first = forecast(&frame);
        assert_eq!(first[&follower.entity], 2.5);
        frame.0.reverse();
        assert_eq!(forecast(&frame), first);
    }

    #[test]
    fn coincident_convoy_release_propagates_dwell_and_carriages_without_query_order_dependence() {
        let (network, points, [a, b, _]) = fixture();
        let mut leader = vehicle(100, a, b, 0.);
        leader.carriages = 2;
        let middle = vehicle(101, a, b, 0.);
        let tail = vehicle(102, a, b, 0.);
        let mut frame = TrafficFrame(vec![leader.clone(), middle.clone(), tail.clone()]);
        let predict = |frame: &TrafficFrame| {
            holds(
                frame,
                &network,
                |entity| points.get(&entity).copied(),
                |entity| if entity == leader.entity { 3. } else { 0. },
                |_| 0.,
                |_| 0.65,
            )
        };
        let first = predict(&frame);
        assert_eq!(first[&leader.entity], 3.);
        let profile = Profile::new(130., 0., true);
        assert!((first[&middle.entity] - (3. + profile.time_to_distance(96.001))).abs() < 0.001);
        assert!(
            (first[&tail.entity] - first[&middle.entity] - profile.time_to_distance(34.001)).abs()
                < 0.001
        );
        frame.0.reverse();
        assert_eq!(predict(&frame), first);
    }
    #[test]
    fn platform_boundaries_and_terminal_turnaround_use_the_same_directional_release_as_physics() {
        let (network, points, [a, b, c]) = fixture();
        let follower = vehicle(101, a, b, 110.);
        let leader = vehicle(100, b, c, 0.);
        let frame = TrafficFrame(vec![leader.clone(), follower.clone()]);
        let times = holds(
            &frame,
            &network,
            |entity| points.get(&entity).copied(),
            |entity| if entity == leader.entity { 4. } else { 0. },
            |_| 0.,
            |_| 0.65,
        );
        assert!(
            (times[&follower.entity] - (4. + (28. / crate::game::motion::ACCELERATION).sqrt()))
                .abs()
                < 0.001
        );
        let follower = vehicle(101, b, c, 110.);
        let leader = vehicle(100, b, c, 125.);
        let times = holds(
            &TrafficFrame(vec![leader.clone(), follower.clone()]),
            &network,
            |entity| points.get(&entity).copied(),
            |entity| if entity == leader.entity { 1. } else { 0. },
            |_| 0.,
            |_| 0.65,
        );
        assert!(
            (times[&follower.entity] - (1. + crate::game::motion::travel_time(5., 0.))).abs()
                < 0.001
        );
    }
    #[test]
    fn clearing_a_long_consist_past_an_intermediate_platform_uses_its_service_time() {
        let (mut network, mut points, [a, b, c]) = fixture();
        let d = Entity::from_bits(4);
        points.insert(d, Vec2::new(390., 0.));
        network.lines[0].stops = vec![a, b, c, d];
        let follower = vehicle(101, b, c, 110.);
        let leader = vehicle(100, b, c, 120.);
        let frame = TrafficFrame(vec![leader.clone(), follower.clone()]);
        let normal = holds(
            &frame,
            &network,
            |entity| points.get(&entity).copied(),
            |_| 0.,
            |_| 0.,
            |_| crate::game::simulation::STATION_DWELL,
        );
        let upgraded = holds(
            &frame,
            &network,
            |entity| points.get(&entity).copied(),
            |_| 0.,
            |_| 0.,
            |entity| {
                if entity == c {
                    crate::game::interchanges::INTERCHANGE_DWELL
                } else {
                    crate::game::simulation::STATION_DWELL
                }
            },
        );
        assert!(
            (normal[&follower.entity]
                - upgraded[&follower.entity]
                - (crate::game::simulation::STATION_DWELL
                    - crate::game::interchanges::INTERCHANGE_DWELL))
                .abs()
                < 0.001
        );
    }
    #[test]
    fn blocked_closed_circle_has_no_departure_until_a_vehicle_is_removed() {
        let (mut network, mut points, [a, b, c]) = fixture();
        points.insert(b, Vec2::new(100., 0.));
        points.insert(c, Vec2::new(50., 86.6));
        network.lines[0].closed = true;
        let vehicles = [(a, b), (b, c), (c, a)]
            .into_iter()
            .enumerate()
            .map(|(index, (from, to))| {
                let mut train = vehicle(100 + index as u64, from, to, 0.);
                train.carriages = 4;
                train.length = crate::game::tracks::path_for(&network, 0, from, to, |entity| {
                    points.get(&entity).copied()
                })
                .unwrap()
                .length();
                train
            })
            .collect();
        let mut frame = TrafficFrame(vehicles);
        let times = holds(
            &frame,
            &network,
            |entity| points.get(&entity).copied(),
            |_| 0.,
            |_| 0.,
            |_| 0.65,
        );
        assert!(times.values().all(|time| time.is_infinite()));
        frame.0.pop();
        assert!(
            holds(
                &frame,
                &network,
                |entity| points.get(&entity).copied(),
                |_| 0.,
                |_| 0.,
                |_| 0.65
            )
            .values()
            .all(|time| time.is_finite())
        );
    }
    #[test]
    fn other_colours_and_opposing_directions_do_not_add_waits() {
        let (network, points, [a, b, _]) = fixture();
        let follower = vehicle(102, a, b, 0.);
        let mut opposite = vehicle(100, a, b, 0.);
        opposite.direction = -1;
        let mut other = vehicle(101, a, b, 0.);
        other.line = 1;
        let times = holds(
            &TrafficFrame(vec![follower.clone(), opposite, other]),
            &network,
            |entity| points.get(&entity).copied(),
            |entity| if entity == follower.entity { 0.2 } else { 10. },
            |_| 0.,
            |_| 0.65,
        );
        assert_eq!(times[&follower.entity], 0.2);
    }
}

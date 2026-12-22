//! Infer a train's hidden rail and motion from its public pose and visible seats.
use super::super::{PublicObservation, PublicTrain};
use crate::game::{
    allocation::LineLoad,
    commands::ObjectId,
    fleet::{RollingStock, TrainTrail},
    motion::{TrainMotion, VehicleKind},
    network::Network,
    passengers::{
        Onboard, PASSENGER_SERVICE_SECONDS, Passenger, PassengerStop, ServicePhase, TRAIN_CAPACITY,
    },
    random::Random,
    simulation::{RailLeg, RetiringTrain, Train},
    stations::Station,
    transfers::{PendingTransfer, RailPlacement, london_departure_tick},
};
use bevy::prelude::*;
use std::collections::HashMap;

fn infer_leg(
    world: &mut World,
    train: &PublicTrain,
    point: Vec2,
) -> Result<(RailLeg, f32, i8), String> {
    let heading = Vec2::from_angle(train.angle);
    let mut best: Option<(f32, RailLeg, f32, i8)> = None;
    let mut edges: Vec<_> = world.resource::<Network>().lines[train.line]
        .connections()
        .collect();
    if edges.is_empty() {
        // A deleted line still owns its riders and its final leg. The observer
        // exposes no old stops, so infer that leg from the nearest station pair.
        let mut candidates: Vec<_> = world
            .query::<(Entity, &ObjectId, &Station)>()
            .iter(world)
            .map(|(entity, id, station)| (station.position.distance_squared(point), id.0, entity))
            .collect();
        candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        if let [from, to, ..] = candidates.as_slice() {
            edges.push((from.2, to.2));
        }
    }
    for (a, b) in edges {
        for (from, to, direction) in [(a, b, 1), (b, a, -1)] {
            let Some(path) = crate::game::tracks::path_for(
                world.resource::<Network>(),
                train.line,
                from,
                to,
                |id| world.get::<Station>(id).map(|s| s.position),
            ) else {
                continue;
            };
            let (distance, error) = path.project(point);
            let (_, angle) = path.sample(distance);
            let mismatch = error + (1. - heading.dot(Vec2::from_angle(angle))) * 30.;
            if best.as_ref().is_none_or(|(score, ..)| mismatch < *score) {
                best = Some((mismatch, RailLeg { from, to, path }, distance, direction));
            }
        }
    }
    best.map(|(_, leg, distance, direction)| (leg, distance, direction))
        .ok_or_else(|| "could not infer a rail for observed train".into())
}

fn public_leg(
    world: &mut World,
    train: &PublicTrain,
    ids: &HashMap<u64, Entity>,
    point: Vec2,
) -> Result<(RailLeg, f32, i8), String> {
    let Some(service) = &train.service else {
        return infer_leg(world, train, point);
    };
    let (Some(from), Some(to)) = (service.from, service.to) else {
        return infer_leg(world, train, point);
    };
    let public_destination = to;
    let from = *ids.get(&from).ok_or("unknown public rail origin")?;
    let to = *ids.get(&to).ok_or("unknown public rail destination")?;
    let network = world.resource::<Network>();
    let path = crate::game::tracks::path_for(network, train.line, from, to, |id| {
        world.get::<Station>(id).map(|s| s.position)
    })
    .ok_or("invalid public rail")?;
    let distance = service.progress * path.length();
    let placement = RailPlacement {
        line: train.line,
        from,
        to,
        distance,
    };
    let direction = service.excluded.iter().find_map(|&(a, b)| {
        if a != public_destination {
            return None;
        }
        RailPlacement {
            from: to,
            to: *ids.get(&b)?,
            ..placement
        }
        .direction(network)
    });
    // At open termini the reflected drop also appears in the exclusion mask.
    let direction = placement.direction(network).or(direction).unwrap_or(1);
    Ok((RailLeg { from, to, path }, distance, direction))
}

pub(super) fn restore(
    world: &mut World,
    train: &PublicTrain,
    observation: &PublicObservation,
    ids: &HashMap<u64, Entity>,
    random: &mut Random,
) -> Result<Option<Entity>, String> {
    let point = Vec2::new(train.x, train.y);
    let (leg, distance, direction) = public_leg(world, train, ids, point)?;
    let service = train.service.as_ref();
    let network = world.resource::<Network>();
    let generation = network.generations[train.line];
    // An inactive train on a removed rail may still occupy a current slot
    // until unloading. The public full-line indicator distinguishes that case.
    let full = observation
        .lines
        .iter()
        .any(|line| line.index == train.line && line.room == Some(false));
    let track_revision = match service {
        Some(s) if s.retired_track && !s.active && !full => generation - 1,
        Some(s) if s.retired_track => generation,
        _ => network
            .link_revision(train.line, leg.from, leg.to)
            .unwrap_or(generation),
    };
    let at_station = distance < 1. || leg.path.length() - distance < 1.;
    let mut trail = TrainTrail::default();
    trail.record(0., point, train.angle);
    let kind = if train.shinkansen {
        VehicleKind::Shinkansen
    } else {
        VehicleKind::Locomotive
    };
    let placement = service.is_some_and(|s| s.placement_pending);
    let speed = service.map_or_else(
        || {
            if at_station {
                0.
            } else {
                random.unit() * kind.definition().max_speed
            }
        },
        |s| s.speed,
    );
    let dwell = if placement {
        let tick = observation.tick;
        (london_departure_tick(tick.saturating_sub(1), tick) - tick) as f32 / 60.
    } else if at_station && speed == 0. {
        random.unit() * crate::game::simulation::STATION_DWELL
    } else {
        0.
    };
    // The next service tick recomputes the operation from the visible platform
    // and seats. Only its clock and the lock survive the public projection.
    let stop = service
        .filter(|s| s.passenger_service && at_station)
        .map(|_| {
            let station = if distance < 0.001 { leg.from } else { leg.to };
            let interval = if world
                .get::<crate::game::interchanges::Interchange>(station)
                .is_some()
            {
                PASSENGER_SERVICE_SECONDS * 0.5
            } else {
                PASSENGER_SERVICE_SECONDS
            };
            PassengerStop {
                station: Some(station),
                phase: ServicePhase::Boarding,
                remaining: random.unit() * interval,
                interval,
                ..Default::default()
            }
        });
    let mut vehicle = world.spawn((
        ObjectId(train.id),
        Train {
            track_revision,
            line: train.line,
            distance,
            direction,
            dwell,
        },
        TrainMotion {
            speed,
            stop_at_next: false,
            placement_departure_pending: placement,
            shinkansen: Some(train.shinkansen),
            kind: None,
        },
        leg,
        RollingStock {
            carriages: train.carriages,
        },
        Onboard {
            capacity: TRAIN_CAPACITY * (train.carriages + 1),
            passengers: train
                .passengers
                .iter()
                .enumerate()
                .flat_map(|(unit, seats)| {
                    seats.iter().map(move |&destination| {
                        let mut passenger = Passenger::new(destination);
                        passenger.unit = Some(unit);
                        passenger
                    })
                })
                .collect(),
        },
        trail,
        Transform::from_xyz(train.x, train.y, 4.).with_rotation(Quat::from_rotation_z(train.angle)),
    ));
    if let Some(stop) = stop {
        vehicle.insert(stop);
    }
    if let Some(service) = service {
        if !service.active {
            vehicle.insert(RetiringTrain { redeploy: false });
        } else if !service.transferable && observation.mode != crate::game::modes::GameMode::Extreme
        {
            return Ok(Some(vehicle.id()));
        }
    }
    Ok(None)
}

/// Infer pending drops from the displayed line capacities. Destinations are not
/// visible, so sample legal links without consulting the source simulation.
pub(super) fn restore_transfers(
    world: &mut World,
    pending: Vec<Entity>,
    observation: &PublicObservation,
    random: &mut Random,
) {
    if pending.is_empty() {
        return;
    }
    let mut trains = world.query::<(Entity, &Train)>();
    let mut load = LineLoad::collect(
        world.resource::<Network>(),
        trains.iter(world).map(|(id, train)| (id, train, None)),
        None,
    );
    for id in pending {
        let source = world.get::<Train>(id).unwrap();
        let leg = world.get::<RailLeg>(id).unwrap();
        let network = world.resource::<Network>();
        let mut reservations = Vec::new();
        let mut alternatives = Vec::new();
        for line in &observation.lines {
            let incoming = line.index != source.line;
            let count = load.0[line.index] + usize::from(incoming);
            let capacity = observation.map.rules().trains_per_line();
            if incoming && (count > capacity || count == capacity && line.room == Some(true)) {
                continue;
            }
            let choices = if incoming && line.room == Some(false) {
                &mut reservations
            } else {
                &mut alternatives
            };
            for (a, b) in network.lines[line.index].connections() {
                for (from, to) in [(a, b), (b, a)] {
                    let target = RailPlacement {
                        line: line.index,
                        from,
                        to,
                        distance: 0.,
                    };
                    if !target.follows_train(
                        network,
                        source.line,
                        (leg.from, leg.to),
                        source.track_revision,
                        source.direction,
                    ) {
                        choices.push(target);
                    }
                }
            }
        }
        let choices = if reservations.is_empty() {
            alternatives
        } else {
            reservations
        };
        let Some(&target) = choices.get(random.index(choices.len())) else {
            // A previous edit can have invalidated the destination.
            world
                .entity_mut(id)
                .insert(PendingTransfer::Locomotive(None, 0, observation.tick));
            continue;
        };
        if target.line != source.line {
            load.reserve(target.line);
        }
        let revision = network
            .link_revision(target.line, target.from, target.to)
            .unwrap();
        world.entity_mut(id).insert(PendingTransfer::Locomotive(
            Some(target),
            revision,
            observation.tick,
        ));
    }
}

//! Infer a train's hidden rail and motion from its public pose and visible seats.
use super::super::PublicTrain;
use crate::game::{
    commands::ObjectId,
    fleet::{RollingStock, TrainTrail},
    motion::{TrainMotion, VehicleKind},
    network::Network,
    passengers::{Onboard, Passenger, TRAIN_CAPACITY},
    random::Random,
    simulation::{RailLeg, Train},
    stations::Station,
};
use bevy::prelude::*;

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

pub(super) fn restore(
    world: &mut World,
    train: &PublicTrain,
    random: &mut Random,
) -> Result<(), String> {
    let point = Vec2::new(train.x, train.y);
    let (leg, distance, direction) = infer_leg(world, train, point)?;
    let at_station = distance < 1. || leg.path.length() - distance < 1.;
    let mut trail = TrainTrail::default();
    trail.record(0., point, train.angle);
    let kind = if train.shinkansen {
        VehicleKind::Shinkansen
    } else {
        VehicleKind::Locomotive
    };
    world.spawn((
        ObjectId(train.id),
        Train {
            track_revision: 0,
            line: train.line,
            distance,
            direction,
            dwell: if at_station {
                random.unit() * crate::game::simulation::STATION_DWELL
            } else {
                0.
            },
        },
        TrainMotion {
            speed: if at_station {
                0.
            } else {
                random.unit() * kind.definition().max_speed
            },
            stop_at_next: false,
            placement_departure_pending: false,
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
    Ok(())
}

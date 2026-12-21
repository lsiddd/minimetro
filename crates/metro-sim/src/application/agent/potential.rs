//! State potential for training. Only its discounted difference contributes to rewards.
use super::Simulator;
use crate::game::{
    network::{MAX_LINES, Network},
    passengers::{Onboard, StationQueue},
    simulation::{RailLeg, RetiringTrain, Train},
    state::{GameResult, OVERCROWDING_DEFEAT_SECONDS, Overcrowding},
    stations::Station,
    transfers::PendingTransfer,
};
use bevy::prelude::*;

const PRESSURE_WEIGHT: f64 = 1.0;

impl Simulator {
    pub fn training_potential(&mut self) -> f64 {
        let world = self.app.world_mut();
        if world.resource::<GameResult>().station.is_some() {
            return 0.;
        }
        let mut vehicles = world.query::<(
            &Train,
            &RailLeg,
            &Onboard,
            Has<RetiringTrain>,
            Option<&PendingTransfer>,
        )>();
        let network = world.resource::<Network>();
        let mut active = [false; MAX_LINES];
        let mut onboard = 0;
        for (train, leg, cargo, retiring, pending) in vehicles.iter(world) {
            onboard += cargo.passengers.len();
            if !retiring
                && !matches!(pending, Some(PendingTransfer::Locomotive(..)))
                && train.route(network).is_some()
                && train.serves_leg(network, leg)
            {
                active[train.line] = true;
            }
        }
        0.5 * onboard as f64 + waiting_potential(world, active)
    }
}

fn waiting_potential(world: &mut World, active: [bool; MAX_LINES]) -> f64 {
    let mut stations = world.query::<(Entity, &StationQueue, &Overcrowding)>();
    let lines = &world.resource::<Network>().lines;
    // One node per staffed line. Any shared platform permits a change.
    let mut distance = [[u8::MAX; MAX_LINES]; MAX_LINES];
    let mut shapes = [0u16; MAX_LINES];
    for (i, line) in lines.iter().enumerate().filter(|(i, _)| active[*i]) {
        distance[i][i] = 0;
        for &station in &line.stops {
            shapes[i] |= 1 << world.get::<Station>(station).unwrap().shape as usize;
            for j in 0..i {
                if active[j] && lines[j].stops.contains(&station) {
                    distance[i][j] = 1;
                    distance[j][i] = 1;
                }
            }
        }
    }
    for k in 0..MAX_LINES {
        for i in 0..MAX_LINES {
            if distance[i][k] == u8::MAX {
                continue;
            }
            for j in 0..MAX_LINES {
                distance[i][j] = distance[i][j].min(distance[i][k].saturating_add(distance[k][j]));
            }
        }
    }
    let mut value = 0.;
    let mut ordered = stations.iter(world).collect::<Vec<_>>();
    ordered.sort_unstable_by_key(|(entity, ..)| entity.to_bits());
    for (station, queue, pressure) in ordered {
        value -= PRESSURE_WEIGHT
            * (f64::from(pressure.seconds) / f64::from(OVERCROWDING_DEFEAT_SECONDS)).powi(2);
        if queue.passengers.is_empty() {
            continue;
        }
        let mut reachable = [0u16; 3];
        for (i, line) in lines.iter().enumerate() {
            if active[i] && line.stops.contains(&station) {
                for (&changes, &targets) in distance[i].iter().zip(&shapes) {
                    if changes != u8::MAX {
                        reachable[changes.min(2) as usize] |= targets;
                    }
                }
            }
        }
        for passenger in &queue.passengers {
            let target = 1 << passenger.destination as usize;
            if let Some(k) = reachable.iter().position(|&mask| mask & target != 0) {
                value += [0.22, 0.14, 0.06][k];
            }
        }
    }
    value
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{passengers::Passenger, stations::Shape};

    #[test]
    fn uses_shortest_staffed_path_and_unclipped_pressure() {
        let mut world = World::new();
        let stops = [
            Shape::Circle,
            Shape::Square,
            Shape::Triangle,
            Shape::Star,
            Shape::Cross,
        ]
        .map(|shape| {
            world
                .spawn(Station {
                    shape,
                    position: Vec2::ZERO,
                })
                .id()
        });
        let mut network = Network::default();
        for (line, pair) in network.lines.iter_mut().zip(stops.windows(2)) {
            line.stops = pair.to_vec();
        }
        world.insert_resource(network);
        world
            .get_mut::<StationQueue>(stops[0])
            .unwrap()
            .passengers
            .extend(
                [
                    Shape::Square,
                    Shape::Triangle,
                    Shape::Star,
                    Shape::Cross,
                    Shape::Gem,
                ]
                .map(Passenger::new),
            );
        let mut active = [true; MAX_LINES];
        assert!((waiting_potential(&mut world, active) - (0.22 + 0.14 + 0.06 + 0.06)).abs() < 1e-9);
        active[1] = false;
        world.get_mut::<Overcrowding>(stops[0]).unwrap().seconds = 46.;
        assert!(
            (waiting_potential(&mut world, active) - (0.22 - (46f64 / 47.).powi(2))).abs() < 1e-9
        );
    }
}

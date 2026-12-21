use super::Simulator;
use crate::game::{
    interchanges::Interchange,
    motion::TrainMotion,
    network::Network,
    passengers::{Onboard, StationQueue},
    simulation::{RailLeg, RetiringTrain, Train},
    state::{OVERCROWDING_DEFEAT_SECONDS, Overcrowding},
    stations::Station,
    transfers::PendingTransfer,
};
use bevy::prelude::*;

pub type CriticRow = [f32; 48];

impl Simulator {
    pub fn training_entities(&mut self) -> Vec<CriticRow> {
        let world = self.app.world_mut();
        let mut stations = world.query::<(
            Entity,
            &Station,
            &StationQueue,
            &Overcrowding,
            Has<Interchange>,
        )>();
        let mut trains = world.query::<(
            Entity,
            &Train,
            &TrainMotion,
            &RailLeg,
            &Onboard,
            Has<RetiringTrain>,
            Has<PendingTransfer>,
        )>();
        let network = world.resource::<Network>();
        // Exact restoration replays entity IDs, but Bevy may rebuild archetypes in another order.
        let mut stations = stations.iter(world).collect::<Vec<_>>();
        let mut trains = trains.iter(world).collect::<Vec<_>>();
        stations.sort_unstable_by_key(|(id, ..)| id.to_bits());
        trains.sort_unstable_by_key(|(id, ..)| id.to_bits());
        let mut rows = Vec::with_capacity(stations.len() + trains.len());
        for (entity, station, queue, pressure, interchange) in stations {
            let mut x = [0.; 48];
            x[0] = 1.;
            x[2] = station.position.x / 550.;
            x[3] = station.position.y / 550.;
            x[4 + station.shape as usize] = 1.;
            for p in &queue.passengers {
                x[14 + p.destination as usize] += 1. / 6.;
            }
            for (j, line) in network.lines.iter().enumerate() {
                x[24 + j] = f32::from(line.stops.contains(&entity));
            }
            x[31] = pressure.seconds / OVERCROWDING_DEFEAT_SECONDS;
            x[32] = queue.passengers.len() as f32 / 8.;
            x[33] = queue.capacity as f32 / 6.;
            x[34] = queue
                .passengers
                .front()
                .map_or(0., |p| queue.waiting_time(p) as f32 / 60.);
            x[35] = f32::from(interchange);
            rows.push(x);
        }
        for (_, train, motion, leg, onboard, retiring, pending) in trains {
            let mut x = [0.; 48];
            x[1] = 1.;
            let (pos, _) = leg.path.sample(train.distance);
            x[2] = pos.x / 550.;
            x[3] = pos.y / 550.;
            if let Some(to) = world.get::<Station>(leg.to) {
                x[4 + to.shape as usize] = 1.;
                x[43] = to.position.x / 550.;
                x[44] = to.position.y / 550.;
            }
            for p in &onboard.passengers {
                x[14 + p.destination as usize] += 1. / 6.;
            }
            x[24 + train.line] = 1.;
            x[31] = motion.speed / 65.;
            x[32] = onboard.passengers.len() as f32 / 6.;
            x[33] = onboard.capacity as f32 / 6.;
            x[34] = train.distance / leg.path.length().max(f32::EPSILON);
            x[35] = train.dwell;
            x[36] = f32::from(train.direction);
            x[37] = f32::from(motion.stop_at_next);
            x[38] = f32::from(motion.placement_departure_pending);
            x[39] = f32::from(!train.serves_leg(network, leg));
            x[40] = f32::from(retiring);
            x[41] = f32::from(pending);
            x[42] = motion.approach_seconds(leg.path.length() - train.distance) / 10.;
            x[45] = motion.max_speed() / 65.;
            if let Some(from) = world.get::<Station>(leg.from) {
                x[46] = from.position.x / 550.;
                x[47] = from.position.y / 550.;
            }
            rows.push(x);
        }
        rows
    }
}

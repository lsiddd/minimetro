//! Current control affordances for visible vehicles. No transfer destination,
//! future demand, private passenger glyphs or scheduled departure time is exposed.
use super::{PublicObservation, Simulator};
use crate::game::{
    allocation::LineLoad,
    commands::ObjectId,
    modes::GameMode,
    motion::TrainMotion,
    network::Network,
    passengers::{PassengerStop, ServicePhase},
    simulation::{RailLeg, RetiringTrain, Train},
    terrain::Terrain,
    transfers::{PendingTransfer, RailPlacement},
};
use bevy::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TrainService {
    pub speed: f32,
    pub placement_pending: bool,
    #[serde(default)]
    pub passenger_service: bool,
    pub retired_track: bool,
    pub holds_tunnel: bool,
    pub active: bool,
    pub transferable: bool,
    pub from: Option<u64>,
    pub to: Option<u64>,
    pub progress: f32,
    pub eta: f32,
    /// Directed drops already served by this train on its own line.
    pub excluded: Vec<(u64, u64)>,
}

pub(super) type Vehicles = QueryState<(Entity, &'static Train, Option<&'static PendingTransfer>)>;

impl Simulator {
    pub fn add_controls(&mut self, observation: &mut PublicObservation) {
        project_controls(
            self.app.world(),
            observation,
            &mut self.observation_cache.vehicles,
        );
    }
}

/// Optional extension to the original v6 glyph projection. The same filters
/// run on the desktop and in the headless collector.
pub fn add_controls(world: &mut World, observation: &mut PublicObservation) {
    let mut vehicles = world.query();
    project_controls(world, observation, &mut vehicles);
}

fn project_controls(world: &World, observation: &mut PublicObservation, vehicles: &mut Vehicles) {
    let network = world.resource::<Network>();
    let load = LineLoad::collect(
        network,
        vehicles.iter(world).map(|(e, t, p)| (e, t, p.copied())),
        None,
    );
    for line in &mut observation.lines {
        line.room = Some(load.allows_for_city(line.index, None, observation.mode, observation.map));
    }
    let visible = |e| {
        let id = world.get::<ObjectId>(e)?.0;
        observation
            .stations
            .binary_search_by_key(&id, |s| s.id)
            .ok()
            .map(|_| id)
    };
    for (entity, train, pending) in vehicles.iter(world) {
        let Some(id) = world.get::<ObjectId>(entity) else {
            continue;
        };
        let Ok(i) = observation.trains.binary_search_by_key(&id.0, |v| v.id) else {
            continue;
        };
        let (Some(leg), Some(motion)) = (
            world.get::<RailLeg>(entity),
            world.get::<TrainMotion>(entity),
        ) else {
            continue;
        };
        let route = train.route(network);
        let retired_track = !train.serves_leg(network, leg);
        let active = route.is_some() && world.get::<RetiringTrain>(entity).is_none();
        let transferable = active && pending.is_none() && observation.mode != GameMode::Extreme;
        let mut excluded = Vec::new();
        if let Some(line) = route.filter(|_| transferable) {
            for (a, b) in line.connections() {
                for (from, to) in [(a, b), (b, a)] {
                    // Only the current leg or a departure from its destination can be excluded.
                    if from != leg.to && (from, to) != (leg.from, leg.to) {
                        continue;
                    }
                    let target = RailPlacement {
                        line: train.line,
                        from,
                        to,
                        distance: 0.,
                    };
                    if target.follows_train(
                        network,
                        train.line,
                        (leg.from, leg.to),
                        train.track_revision,
                        train.direction,
                    ) && let (Some(x), Some(y)) = (visible(from), visible(to))
                    {
                        excluded.push((x, y));
                    }
                }
            }
        }
        let length = leg.path.length();
        observation.trains[i].service = Some(TrainService {
            speed: motion.speed,
            placement_pending: motion.placement_departure_pending,
            passenger_service: world.get::<PassengerStop>(entity).is_some_and(|stop| {
                stop.withdrawal.is_some()
                    || matches!(
                        stop.phase,
                        ServicePhase::Boarding
                            | ServicePhase::Transferring
                            | ServicePhase::Unloading
                    )
            }),
            retired_track,
            holds_tunnel: retired_track
                && world.resource::<Terrain>().cached_needs_tunnel(&leg.path),
            active,
            transferable,
            from: visible(leg.from),
            to: visible(leg.to),
            progress: (train.distance / length.max(f32::EPSILON)).clamp(0., 1.),
            eta: motion.approach_seconds(length - train.distance),
            excluded,
        });
    }
}

//! Finite rolling stock, assignment and recovery after passengers disembark.
use crate::game::{
    network::Network,
    passengers::{Onboard, TRAIN_CAPACITY},
    simulation::{RailLeg, RetiringTrain, Train, TrainArrived, spawn_train},
    state::GameState,
    stations::Station,
};
use bevy::prelude::*;
use std::collections::{BTreeMap, HashSet, VecDeque};
/// Stock held by an uncommitted placement. Independent of its input source.
#[derive(Resource, Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct StockReservations {
    pub locomotives: usize,
    pub carriages: usize,
}

pub const CARRIAGE_SPACING: f32 = 31.;
#[derive(Resource, Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Fleet {
    pub shinkansens: usize,
    pub locomotives: usize,
    pub carriages: usize,
    /// Line index and generation for which an initial locomotive has been assigned.
    pub serviced: BTreeMap<usize, u64>,
}
impl Default for Fleet {
    fn default() -> Self {
        Self {
            locomotives: 3,
            shinkansens: 0,
            carriages: 0,
            serviced: BTreeMap::new(),
        }
    }
}
#[derive(Component, Default, Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RollingStock {
    pub carriages: usize,
}
#[derive(Resource, Default, Debug, PartialEq, Eq)]
pub struct FleetUsage {
    pub locomotives_free: usize,
    pub carriages_free: usize,
    pub pending_transfers: usize,
    pub line_load: crate::game::allocation::LineLoad,
}
#[derive(Message, Debug, Clone, Copy)]
pub enum FleetCommand {
    Deploy(usize),
    Attach(usize),
    Recall(usize),
}

/// A short distance-indexed history lets coupled carriages follow corners.
#[derive(Component, Default, Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TrainTrail {
    distance: f64,
    #[serde(with = "crate::game::serialization::trail")]
    samples: VecDeque<(f64, Vec2, f32)>,
}
impl TrainTrail {
    pub(crate) fn save_valid(&self) -> bool {
        self.distance.is_finite()
            && self.distance >= 0.
            && self.samples.len() <= 100_000
            && self.samples.iter().all(|(distance, position, angle)| {
                distance.is_finite()
                    && *distance >= 0.
                    && *distance <= self.distance
                    && position.is_finite()
                    && angle.is_finite()
            })
            && self
                .samples
                .iter()
                .zip(self.samples.iter().skip(1))
                .all(|(a, b)| a.0 < b.0)
    }
    pub fn record(&mut self, travelled: f32, position: Vec2, angle: f32) {
        self.record_retaining(travelled, position, angle, 180.);
    }
    pub fn record_for_carriages(
        &mut self,
        travelled: f32,
        position: Vec2,
        angle: f32,
        carriages: usize,
    ) {
        let retention = (carriages as f32 * CARRIAGE_SPACING + 64.).max(180.);
        self.record_retaining(travelled, position, angle, retention);
    }
    fn record_retaining(&mut self, travelled: f32, position: Vec2, angle: f32, retention: f32) {
        self.distance += f64::from(travelled);
        if travelled > 0.0001 || self.samples.is_empty() {
            self.samples.push_back((self.distance, position, angle));
        }
        while self.samples.len() > 2 && self.samples[1].0 < self.distance - f64::from(retention) {
            self.samples.pop_front();
        }
    }
    pub fn pose(&self, offset: f32, fallback: Vec2, angle: f32) -> (Vec2, f32) {
        let target = self.distance - f64::from(offset);
        let Some(first) = self.samples.front() else {
            return (fallback, angle);
        };
        if target <= first.0 {
            return (first.1, first.2);
        }
        for (a, b) in self.samples.iter().zip(self.samples.iter().skip(1)) {
            if target <= b.0 {
                let t = ((target - a.0) / (b.0 - a.0)) as f32;
                let delta = (b.2 - a.2 + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU)
                    - std::f32::consts::PI;
                return (a.1.lerp(b.1, t), a.2 + delta * t);
            }
        }
        let last = self.samples.back().unwrap();
        (last.1, last.2)
    }
}
pub struct FleetPlugin;
impl Plugin for FleetPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<StockReservations>()
            .init_resource::<crate::game::progression::WeeklyProgress>()
            .init_resource::<Fleet>()
            .init_resource::<FleetUsage>()
            .add_message::<FleetCommand>()
            .add_systems(
                Update,
                apply_commands.in_set(super::schedule::GameSet::FleetCommands),
            )
            .add_systems(PostUpdate, update_usage);
    }
}
type Vehicles<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static mut Train,
        &'static RailLeg,
        &'static mut RollingStock,
        &'static mut Onboard,
        Option<&'static RetiringTrain>,
    ),
>;
type PlacementQueries<'w, 's> = (
    Query<'w, 's, (), With<crate::game::interchanges::Interchange>>,
    Query<'w, 's, (Entity, &'static crate::game::transfers::PendingTransfer)>,
);
type FleetContext<'w> = (
    crate::game::state::CommandState<'w>,
    Res<'w, Network>,
    Res<'w, Fleet>,
    Res<'w, crate::game::progression::WeeklyProgress>,
    Res<'w, StockReservations>,
    Res<'w, crate::game::state::GameResult>,
    Res<'w, crate::game::modes::ModeSelection>,
    Option<Res<'w, crate::game::maps::MapSelection>>,
);
fn apply_commands(
    mut commands: Commands,
    mut requests: MessageReader<FleetCommand>,
    context: FleetContext,
    mut vehicles: Vehicles,
    mut arrivals: MessageWriter<TrainArrived>,
    stations: Query<&Station>,
    placement: PlacementQueries,
) {
    if requests.is_empty() {
        return;
    }
    let (state, network, fleet, weekly, held, result, mode, maps) = context;
    let city = maps
        .as_ref()
        .map_or(crate::game::maps::CityMap::Procedural, |maps| maps.active);
    let (facilities, pending) = placement;
    // Resource mutations stay available during planning pauses, never through a modal screen.
    if !matches!(state.get(), GameState::Playing | GameState::Paused)
        || weekly.offers.is_some()
        || result.station.is_some()
    {
        requests.clear();
        return;
    }
    let mut deployments = [0; crate::game::network::MAX_LINES];
    let mut retirements = HashSet::new();
    let mut load = crate::game::allocation::LineLoad::collect(
        &network,
        vehicles.iter().map(|(entity, train, _, _, _, _)| {
            (
                entity,
                train,
                pending.get(entity).ok().map(|(_, pending)| *pending),
            )
        }),
        None,
    );
    for request in requests.read() {
        match *request {
            FleetCommand::Deploy(line)
                if line < network.unlocked
                    && load.allows_for_city(line, None, mode.active, city)
                    && network.lines[line].stops.len() >= 2
                    && vehicles.iter().count()
                        + deployments.iter().sum::<usize>()
                        + held.locomotives
                        < fleet.locomotives =>
            {
                let count = vehicles
                    .iter()
                    .filter(|(_, t, _, _, _, _)| t.line == line && t.route(&network).is_some())
                    .count()
                    + deployments[line];
                if spawn_train(
                    &mut commands,
                    &network,
                    line,
                    count,
                    &stations,
                    &facilities,
                    &mut arrivals,
                )
                .is_some()
                {
                    deployments[line] += 1;
                    load.reserve(line);
                }
            }
            FleetCommand::Attach(line)
                if line < network.unlocked
                    && network.lines[line].stops.len() >= 2
                    && vehicles
                        .iter()
                        .map(|(_, _, _, s, _, _)| s.carriages)
                        .sum::<usize>()
                        + held.carriages
                        < fleet.carriages =>
            {
                let target = vehicles
                    .iter()
                    .filter(|(e, t, _, _, _, r)| {
                        t.line == line
                            && t.route(&network).is_some()
                            && r.is_none()
                            && !retirements.contains(e)
                            && pending.get(*e).is_err()
                    })
                    .min_by_key(|(e, _, _, s, _, _)| (s.carriages, e.to_bits()))
                    .map(|(e, _, _, _, _, _)| e);
                if let Some(entity) = target
                    && let Ok((_, _, _, mut stock, mut onboard, _)) = vehicles.get_mut(entity)
                {
                    stock.carriages += 1;
                    onboard.capacity = TRAIN_CAPACITY * (1 + stock.carriages);
                }
            }
            FleetCommand::Recall(line) if mode.active != crate::game::modes::GameMode::Extreme => {
                if let Some((entity, _, _, _, _, _)) = vehicles
                    .iter()
                    .filter(|(e, t, _, _, _, r)| {
                        t.line == line
                            && t.route(&network).is_some()
                            && r.is_none()
                            && !retirements.contains(e)
                            && pending.get(*e).is_err()
                    })
                    .max_by_key(|(e, _, _, _, _, _)| e.to_bits())
                {
                    // Commands publish the component after this system. Reserve
                    // the choice now so another request can select the next train.
                    retirements.insert(entity);
                    if let Ok((_, mut train, _, _, _, _)) = vehicles.get_mut(entity)
                        && train.distance < 0.001
                    {
                        // Keep a ready-but-queued train at its platform until retirement
                        // unloads its passengers in the following fixed service pass.
                        train.dwell = train.dwell.max(crate::game::simulation::STATION_DWELL);
                    }
                    commands
                        .entity(entity)
                        .insert(RetiringTrain { redeploy: false });
                }
            }
            _ => {}
        }
    }
}
pub(super) fn update_usage(
    fleet: Res<Fleet>,
    network: Res<Network>,
    vehicles: Query<(
        Entity,
        &Train,
        &RollingStock,
        Option<&crate::game::transfers::PendingTransfer>,
    )>,
    mut usage: ResMut<FleetUsage>,
    pending: Query<&crate::game::transfers::PendingTransfer>,
    held: Res<StockReservations>,
) {
    let updated = FleetUsage {
        line_load: crate::game::allocation::LineLoad::collect(
            &network,
            vehicles
                .iter()
                .map(|(entity, train, _, pending)| (entity, train, pending.copied())),
            None,
        ),
        pending_transfers: pending.iter().count(),
        locomotives_free: fleet
            .locomotives
            .saturating_sub(vehicles.iter().count() + held.locomotives),
        carriages_free: fleet.carriages.saturating_sub(
            vehicles
                .iter()
                .map(|(_, _, s, _)| s.carriages)
                .sum::<usize>()
                + held.carriages,
        ),
    };
    if *usage != updated {
        *usage = updated;
    }
}

#[cfg(test)]
mod trail_tests {
    use super::*;

    #[test]
    fn small_movements_still_advance_the_trail_after_a_long_journey() {
        let mut trail = TrainTrail::default();
        trail.record(100_000., Vec2::ZERO, 0.);
        trail.record(0.001, Vec2::X, 0.);
        assert!(trail.save_valid());
        assert_eq!(trail.pose(0., Vec2::ZERO, 0.).0, Vec2::X);
        let restored: TrainTrail = ron::from_str(&ron::to_string(&trail).unwrap()).unwrap();
        let midpoint = restored.pose(0.0005, Vec2::ZERO, 0.).0;
        assert!(midpoint.distance(Vec2::X * 0.5) < 1e-5);
    }
}

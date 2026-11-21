//! Transactional vehicle placement. Loaded stock changes ownership only at a station.
use crate::game::{
    fleet::{Fleet, RollingStock, TrainTrail},
    geometry::TrackPath,
    network::Network,
    passengers::{Onboard, PassengerService, TRAIN_CAPACITY},
    simulation::{RailLeg, RetiringTrain, SimulationSet, Train, TrainMotion},
    state::GameState,
    stations::Station,
};
use bevy::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RailPlacement {
    pub line: usize,
    #[serde(with = "crate::game::serialization::entity")]
    pub from: Entity,
    #[serde(with = "crate::game::serialization::entity")]
    pub to: Entity,
    pub distance: f32,
}
impl RailPlacement {
    pub fn valid(&self, network: &Network) -> bool {
        if self.line >= network.unlocked
            || self.line >= network.lines.len()
            || !self.distance.is_finite()
            || self.distance < 0.0
        {
            return false;
        }
        self.direction(network).is_some()
    }
    pub fn direction(&self, network: &Network) -> Option<i8> {
        let line = network.lines.get(self.line)?;
        let follows = |from, to| {
            line.stops
                .windows(2)
                .any(|pair| pair[0] == from && pair[1] == to)
                || (line.closed
                    && line.stops.last() == Some(&from)
                    && line.stops.first() == Some(&to))
        };
        if follows(self.from, self.to) {
            Some(1)
        } else if follows(self.to, self.from) {
            Some(-1)
        } else {
            None
        }
    }
}
#[derive(Component, Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub enum PendingTransfer {
    Locomotive(Option<RailPlacement>),
    Carriage {
        index: usize,
        #[serde(with = "crate::game::serialization::option_entity")]
        target: Option<Entity>,
    },
}
impl PendingTransfer {
    pub fn incoming_to(&self, entity: Entity) -> bool {
        matches!(self,Self::Carriage {target:Some(target),..} if *target==entity)
    }
}
#[derive(Message, Debug, Clone, Copy)]
pub enum VehicleCommand {
    Deploy(RailPlacement),
    Attach(Entity),
    MoveLocomotive {
        source: Entity,
        target: Option<RailPlacement>,
    },
    MoveCarriage {
        source: Entity,
        index: usize,
        target: Option<Entity>,
    },
}
#[derive(Resource, Default)]
struct Requests(bevy::ecs::message::MessageCursor<VehicleCommand>);
pub struct TransfersPlugin;
impl Plugin for TransfersPlugin {
    fn build(&self, app: &mut App) {
        app.add_message::<VehicleCommand>()
            .init_resource::<Requests>()
            // Fleet commands spawn through Commands. Publish those entities
            // before direct placement checks the shared stock and line slots.
            .configure_sets(
                Update,
                super::schedule::GameSet::Transfers.after(super::schedule::GameSet::FleetCommands),
            )
            .add_systems(
                Update,
                (accept_requests, resolve_transfers)
                    .chain()
                    .in_set(super::schedule::GameSet::Transfers),
            )
            .add_systems(
                FixedUpdate,
                resolve_transfers
                    .after(SimulationSet::Move)
                    .before(PassengerService),
            );
    }
}
fn allowed(world: &World) -> bool {
    matches!(
        crate::game::state::command_state(
            world.resource::<State<GameState>>(),
            world.resource::<NextState<GameState>>(),
        ),
        GameState::Playing | GameState::Paused
    ) && world
        .resource::<crate::game::progression::WeeklyProgress>()
        .offers
        .is_none()
        && world
            .resource::<crate::game::state::GameResult>()
            .station
            .is_none()
}
fn active_vehicle(world: &World, target: Entity) -> bool {
    world.get::<Train>(target).is_some_and(|t| {
        t.line < world.resource::<Network>().unlocked
            && world.resource::<Network>().lines[t.line].stops.len() >= 2
    })
}
fn can_attach(world: &mut World, target: Entity) -> bool {
    active_vehicle(world, target)
        && world.get::<RetiringTrain>(target).is_none()
        && world.get::<PendingTransfer>(target).is_none()
        && world.get::<RollingStock>(target).is_some()
}
fn placement_path(world: &World, target: RailPlacement) -> Option<TrackPath> {
    if !target.valid(world.resource::<Network>()) {
        return None;
    }
    let path = crate::game::tracks::path_for(
        world.resource::<Network>(),
        target.line,
        target.from,
        target.to,
        |entity| world.get::<Station>(entity).map(|station| station.position),
    )?;
    (target.distance <= path.length() + 0.01).then_some(path)
}
pub(crate) fn accept_requests(world: &mut World) {
    let requests = world.resource_scope(|world, mut cursor: Mut<Requests>| {
        cursor
            .0
            .read(world.resource::<Messages<VehicleCommand>>())
            .copied()
            .collect::<Vec<_>>()
    });
    if !allowed(world) {
        return;
    }
    for request in requests {
        if world.resource::<crate::game::modes::ModeSelection>().active
            == crate::game::modes::GameMode::Extreme
            && matches!(
                request,
                VehicleCommand::MoveLocomotive { .. } | VehicleCommand::MoveCarriage { .. }
            )
        {
            continue;
        }
        match request {
            VehicleCommand::Deploy(target) => {
                let used = world.query::<&Train>().iter(world).count();
                let held = world
                    .resource::<crate::game::fleet::StockReservations>()
                    .locomotives;
                if used + held >= world.resource::<Fleet>().locomotives
                    || !crate::game::allocation::available(world, target.line, None)
                {
                    continue;
                }
                let Some(path) = placement_path(world, target) else {
                    continue;
                };
                let (p, a) = path.sample(target.distance);
                let direction = target.direction(world.resource::<Network>()).unwrap();
                let mut trail = TrainTrail::default();
                trail.record(0.0, p, a);
                let dwell = if target.distance < 0.001 {
                    if world
                        .get::<crate::game::interchanges::Interchange>(target.from)
                        .is_some()
                    {
                        crate::game::interchanges::INTERCHANGE_DWELL
                    } else {
                        crate::game::simulation::STATION_DWELL
                    }
                } else {
                    0.0
                };
                world.spawn((
                    Train {
                        line: target.line,
                        distance: target.distance,
                        direction,
                        dwell,
                    },
                    RailLeg {
                        from: target.from,
                        to: target.to,
                        path,
                    },
                    trail,
                    Transform::from_translation(p.extend(4.0))
                        .with_rotation(Quat::from_rotation_z(a)),
                ));
                world.resource_mut::<Fleet>().serviced.insert(target.line);
            }
            VehicleCommand::Attach(target) => {
                let used: usize = world
                    .query::<&RollingStock>()
                    .iter(world)
                    .map(|s| s.carriages)
                    .sum();
                let held = world
                    .resource::<crate::game::fleet::StockReservations>()
                    .carriages;
                if used + held >= world.resource::<Fleet>().carriages || !can_attach(world, target)
                {
                    continue;
                }
                world.get_mut::<RollingStock>(target).unwrap().carriages += 1;
                let count = world.get::<RollingStock>(target).unwrap().carriages;
                world.get_mut::<Onboard>(target).unwrap().capacity = TRAIN_CAPACITY * (1 + count);
            }
            VehicleCommand::MoveLocomotive { source, target } => {
                if world.get::<Train>(source).is_none()
                    || world.get::<PendingTransfer>(source).is_some()
                    || world.get::<RetiringTrain>(source).is_some()
                {
                    continue;
                }
                if target.is_some_and(|t| {
                    placement_path(world, t).is_none()
                        || !crate::game::allocation::available(world, t.line, Some(source))
                }) {
                    continue;
                }
                world
                    .entity_mut(source)
                    .insert(PendingTransfer::Locomotive(target));
            }
            VehicleCommand::MoveCarriage {
                source,
                index,
                target,
            } => {
                if world.get::<Train>(source).is_none()
                    || world.get::<RetiringTrain>(source).is_some()
                    || world.get::<PendingTransfer>(source).is_some()
                    || world
                        .get::<RollingStock>(source)
                        .is_none_or(|s| index == 0 || index > s.carriages)
                {
                    continue;
                }
                if target.is_some_and(|t| t == source || !can_attach(world, t)) {
                    continue;
                }
                world
                    .entity_mut(source)
                    .insert(PendingTransfer::Carriage { index, target });
            }
        }
    }
}
fn waiting_at(world: &World, entity: Entity) -> Option<Entity> {
    if world.get::<TrainMotion>(entity)?.speed > 0.001 {
        return None;
    }
    let train = world.get::<Train>(entity)?;
    let leg = world.get::<RailLeg>(entity)?;
    if train.distance < 0.001 {
        Some(leg.from)
    } else if train.distance >= leg.path.length() {
        Some(leg.to)
    } else {
        None
    }
}
/// Exclusive processing keeps updates to two vehicles and a queue atomic.
fn resolve_transfers(world: &mut World) {
    if !allowed(world) {
        return;
    }
    let mut pending = world
        .query::<(Entity, &PendingTransfer)>()
        .iter(world)
        .map(|(e, p)| (e, *p))
        .collect::<Vec<_>>();
    // Rendering components and save restoration change archetype query order.
    // Resolve noncommutative stock transfers by the preserved entity order.
    pending.sort_by_key(|(source, _)| source.to_bits());
    for (source, transfer) in pending {
        let Some(station) = waiting_at(world, source) else {
            continue;
        };
        match transfer {
            PendingTransfer::Locomotive(target) => {
                let path = target.and_then(|t| placement_path(world, t));
                if target.is_some() && path.is_none()
                    || target.is_some_and(|target| {
                        !crate::game::allocation::available(world, target.line, Some(source))
                    })
                {
                    world.entity_mut(source).remove::<PendingTransfer>();
                    continue;
                }
                // Passenger service owns the temporal unload. Keep ownership and
                // the pending request intact while paused or between events.
                if world
                    .get::<Onboard>(source)
                    .is_some_and(|o| !o.passengers.is_empty())
                {
                    continue;
                }
                let old_line = world.get::<Train>(source).unwrap().line;
                world.resource_mut::<Fleet>().serviced.insert(old_line);
                if let (Some(target), Some(path)) = (target, path) {
                    let (p, a) = path.sample(target.distance);
                    let direction = target.direction(world.resource::<Network>()).unwrap();
                    let mut trail = TrainTrail::default();
                    trail.record(0.0, p, a);
                    let dwell = if target.distance < 0.001 {
                        if world
                            .get::<crate::game::interchanges::Interchange>(target.from)
                            .is_some()
                        {
                            crate::game::interchanges::INTERCHANGE_DWELL
                        } else {
                            crate::game::simulation::STATION_DWELL
                        }
                    } else {
                        0.0
                    };
                    let shinkansen = world.get::<TrainMotion>(source).and_then(|m| m.shinkansen);
                    let kind = world.get::<TrainMotion>(source).and_then(|m| m.kind);
                    world
                        .entity_mut(source)
                        .remove::<(PendingTransfer, RetiringTrain)>()
                        .insert(crate::game::passengers::PassengerStop::default())
                        .insert((
                            Train {
                                line: target.line,
                                distance: target.distance,
                                direction,
                                dwell,
                            },
                            TrainMotion {
                                shinkansen,
                                kind,
                                ..default()
                            },
                            RailLeg {
                                from: target.from,
                                to: target.to,
                                path,
                            },
                            trail,
                            Transform::from_translation(p.extend(4.0))
                                .with_rotation(Quat::from_rotation_z(a)),
                        ));
                    world.resource_mut::<Fleet>().serviced.insert(target.line);
                } else {
                    world.despawn(source);
                }
            }
            PendingTransfer::Carriage { index, target } => {
                let valid = world
                    .get::<RollingStock>(source)
                    .is_some_and(|s| index > 0 && index <= s.carriages)
                    && target.is_none_or(|t| {
                        active_vehicle(world, t)
                            && world.get::<RetiringTrain>(t).is_none()
                            && world.get::<PendingTransfer>(t).is_none()
                            && world.get::<RollingStock>(t).is_some()
                    });
                if !valid {
                    world.entity_mut(source).remove::<PendingTransfer>();
                    continue;
                }
                if world
                    .get::<crate::game::passengers::PassengerStop>(source)
                    .is_none_or(|s| {
                        s.station != Some(station)
                            || s.withdrawal.as_ref().is_none_or(|w| {
                                w.carriage != Some(index) || !w.passengers.is_empty()
                            })
                    })
                {
                    continue;
                }
                let count = {
                    let mut stock = world.get_mut::<RollingStock>(source).unwrap();
                    stock.carriages -= 1;
                    stock.carriages
                };
                {
                    let mut onboard = world.get_mut::<Onboard>(source).unwrap();
                    onboard.assign_units();
                    onboard.capacity = TRAIN_CAPACITY * (1 + count);
                    for passenger in &mut onboard.passengers {
                        if let Some(unit) = &mut passenger.unit
                            && *unit > index
                        {
                            *unit -= 1;
                        }
                    }
                }
                if let Some(target) = target {
                    let count = {
                        let mut stock = world.get_mut::<RollingStock>(target).unwrap();
                        stock.carriages += 1;
                        stock.carriages
                    };
                    world.get_mut::<Onboard>(target).unwrap().capacity =
                        TRAIN_CAPACITY * (1 + count);
                }
                world.entity_mut(source).remove::<PendingTransfer>();
            }
        }
    }
}
#[cfg(feature = "test-support")]
pub(crate) fn unload(world: &mut World, source: Entity, station: Entity, carriage: Option<usize>) {
    use crate::game::passengers::{PassengerStats, StationQueue};
    let shape = world.get::<Station>(station).unwrap().shape;
    let passengers = {
        let mut onboard = world.get_mut::<Onboard>(source).unwrap();
        onboard.assign_units();
        std::mem::take(&mut onboard.passengers)
    };
    let mut remaining = Vec::new();
    let mut waiting = Vec::new();
    let mut completed = Vec::new();
    for (i, p) in passengers.into_iter().enumerate() {
        if p.destination == shape {
            completed.push(p);
        } else if carriage.is_none_or(|carriage| p.unit.unwrap_or(i / TRAIN_CAPACITY) == carriage) {
            waiting.push(p);
        } else {
            remaining.push(p);
        }
    }
    world.get_mut::<Onboard>(source).unwrap().passengers = remaining;
    world
        .get_mut::<StationQueue>(station)
        .unwrap()
        .passengers
        .extend(waiting);
    let mut stats = world.resource_mut::<PassengerStats>();
    for passenger in completed {
        stats.record_delivery(passenger);
    }
}

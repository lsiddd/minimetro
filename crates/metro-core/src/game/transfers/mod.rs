//! Transactional vehicle placement. Loaded stock changes ownership only at a station.
use crate::game::{
    fleet::{Fleet, RollingStock, TrainTrail},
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
    /// Alternate departures between the first and middle stations on an open line.
    pub(crate) fn for_line(network: &Network, line: usize, assigned: usize) -> Option<Self> {
        let route = network.lines.get(line)?;
        let alternate = assigned % 2 == 1;
        let start = if alternate { route.stops.len() / 2 } else { 0 };
        let mut direction = if alternate && !route.closed { -1 } else { 1 };
        let from = *route.stops.get(start)?;
        let to = crate::game::simulation::next_stop(route, from, &mut direction)?;
        Some(Self {
            line,
            from,
            to,
            distance: 0.,
        })
    }

    pub(crate) fn resolve(
        self,
        network: &Network,
        position: impl Fn(Entity) -> Option<Vec2>,
        interchange: impl Fn(Entity) -> bool,
    ) -> Option<PlacedTrain> {
        let direction = self.valid_direction(network)?;
        let path = crate::game::tracks::path_for(network, self.line, self.from, self.to, position)?;
        if self.distance > path.length() + 0.01 {
            return None;
        }
        let dwell = if self.distance >= 0.001 {
            0.
        } else if interchange(self.from) {
            crate::game::interchanges::INTERCHANGE_DWELL
        } else {
            crate::game::simulation::STATION_DWELL
        };
        Some(PlacedTrain {
            train: Train {
                track_revision: network.link_revision(self.line, self.from, self.to)?,
                line: self.line,
                distance: self.distance.min(path.length()),
                direction,
                dwell,
            },
            leg: RailLeg {
                from: self.from,
                to: self.to,
                path,
            },
        })
    }
    pub fn valid(&self, network: &Network) -> bool {
        self.valid_direction(network).is_some()
    }

    /// A locomotive already on its current or following directed link ignores that drop.
    /// Read the physical leg even when an edit has replaced the route underneath it.
    pub fn follows_train(
        self,
        network: &Network,
        line: usize,
        (from, to): (Entity, Entity),
        track_revision: u64,
        mut direction: i8,
    ) -> bool {
        if self.line != line {
            return false;
        }
        let current = network.retains_link(line, from, to, track_revision);
        if current && (self.from, self.to) == (from, to) {
            return true;
        }
        self.from == to
            && Some(self.to)
                == network
                    .lines
                    .get(line)
                    .and_then(|route| crate::game::simulation::next_stop(route, to, &mut direction))
                    .or_else(|| current.then_some(from))
    }

    fn valid_direction(&self, network: &Network) -> Option<i8> {
        if self.line >= network.unlocked || !self.distance.is_finite() || self.distance < 0. {
            return None;
        }
        self.direction(network)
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
/// The same resolved position initializes new rolling stock and relocated vehicles.
pub(crate) struct PlacedTrain {
    pub train: Train,
    pub leg: RailLeg,
}
/// London passenger scheduling as traced in ADR 0004. The creation pulse is
/// recorded without lookahead. Activation can occur much later for a transfer.
pub fn london_departure_tick(order: u64, active: u64) -> u64 {
    const PULSE: u64 = 25;
    const LOOKAHEAD: u64 = 9;
    let first = order / PULSE + 1;
    let scheduled = first.max(active.saturating_add(LOOKAHEAD) / PULSE);
    active.max(scheduled.saturating_mul(PULSE))
}
pub(crate) fn clock_tick(world: &World) -> u64 {
    world
        .get_resource::<crate::game::state::GameClock>()
        .map_or(0, |clock| (clock.elapsed * 60.).round() as u64)
}
impl PlacedTrain {
    pub(crate) fn start_motion(
        &mut self,
        world: &World,
        order: u64,
        mut motion: TrainMotion,
    ) -> TrainMotion {
        let london = world
            .get_resource::<crate::game::maps::MapSelection>()
            .is_some_and(|map| map.active == crate::game::maps::CityMap::London);
        if london && self.train.distance > 0. {
            let active = clock_tick(world);
            let delay = london_departure_tick(order, active) - active;
            self.train.dwell = delay as f32 / 60.;
            motion.placement_departure_pending = delay != 0;
        }
        motion
    }

    pub(crate) fn placement(&self) -> RailPlacement {
        RailPlacement {
            line: self.train.line,
            from: self.leg.from,
            to: self.leg.to,
            distance: self.train.distance,
        }
    }

    pub(crate) fn into_bundle(self) -> impl Bundle {
        let (point, angle) = self.leg.path.sample(self.train.distance);
        let mut trail = TrainTrail::default();
        trail.record(0., point, angle);
        (
            self.train,
            self.leg,
            trail,
            Transform::from_translation(point.extend(4.))
                .with_rotation(Quat::from_rotation_z(angle)),
        )
    }
}

#[derive(Component, Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub enum PendingTransfer {
    /// Target, physical network revision at issue and passenger-clock tick at issue.
    Locomotive(Option<RailPlacement>, u64, u64),
    Carriage {
        index: usize,
        #[serde(with = "crate::game::serialization::option_entity")]
        target: Option<Entity>,
    },
}
impl PendingTransfer {
    pub(crate) fn reserved_line(self, network: &Network) -> Option<usize> {
        if let Self::Locomotive(Some(target), revision, _) = self
            && network.retains_link(target.line, target.from, target.to, revision)
        {
            Some(target.line)
        } else {
            None
        }
    }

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
                // The last unloading event releases the stock at this platform.
                // Another fixed tick may depart before the next rendered frame.
                resolve_transfers
                    .after(SimulationSet::Move)
                    .after(PassengerService)
                    .before(crate::game::state::LifecycleSet),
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
    world
        .get::<Train>(target)
        .is_some_and(|t| t.route(world.resource::<Network>()).is_some())
}
fn can_attach(world: &mut World, target: Entity) -> bool {
    active_vehicle(world, target)
        && world.get::<RetiringTrain>(target).is_none()
        && world.get::<PendingTransfer>(target).is_none()
        && world.get::<RollingStock>(target).is_some()
}
fn resolve_placement(world: &World, target: RailPlacement) -> Option<PlacedTrain> {
    target.resolve(
        world.resource::<Network>(),
        |id| world.get::<Station>(id).map(|station| station.position),
        |id| {
            world
                .get::<crate::game::interchanges::Interchange>(id)
                .is_some()
        },
    )
}
pub(crate) fn accept_requests(world: &mut World) {
    if world.resource::<Messages<VehicleCommand>>().is_empty() {
        return;
    }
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
                let Some(mut placed) = resolve_placement(world, target) else {
                    continue;
                };
                let motion = placed.start_motion(world, clock_tick(world), TrainMotion::default());
                world.spawn((placed.into_bundle(), motion));
                let generation = world.resource::<Network>().generations[target.line];
                world
                    .resource_mut::<Fleet>()
                    .serviced
                    .insert(target.line, generation);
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
                let Some(train) = world.get::<Train>(source) else {
                    continue;
                };
                if !active_vehicle(world, source)
                    || world.get::<PendingTransfer>(source).is_some()
                    || world.get::<RetiringTrain>(source).is_some()
                {
                    continue;
                }
                if let Some(target) = target {
                    let Some(leg) = world.get::<RailLeg>(source) else {
                        continue;
                    };
                    if target.follows_train(
                        world.resource::<Network>(),
                        train.line,
                        (leg.from, leg.to),
                        train.track_revision,
                        train.direction,
                    ) || resolve_placement(world, target).is_none()
                        || !crate::game::allocation::available(world, target.line, Some(source))
                    {
                        continue;
                    }
                }
                let revision = world.resource::<Network>().revision;
                let order_tick = clock_tick(world);
                world
                    .entity_mut(source)
                    .insert(PendingTransfer::Locomotive(target, revision, order_tick));
            }
            VehicleCommand::MoveCarriage {
                source,
                index,
                target,
            } => {
                if !active_vehicle(world, source)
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
    let motion = world.get::<TrainMotion>(entity)?;
    if motion.speed > 0.001 || motion.placement_departure_pending {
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
fn resolve_transfers(world: &mut World, transfers: &mut QueryState<(Entity, &PendingTransfer)>) {
    let mut pending = transfers
        .iter(world)
        .map(|(e, p)| (e, *p))
        .collect::<Vec<_>>();
    if pending.is_empty() || !allowed(world) {
        return;
    }
    // Rendering components and save restoration change archetype query order.
    // Resolve noncommutative stock transfers by the preserved entity order.
    pending.sort_by_key(|(source, _)| source.to_bits());
    for (source, transfer) in pending {
        let Some(station) = waiting_at(world, source) else {
            continue;
        };
        match transfer {
            PendingTransfer::Locomotive(target, _, order_tick) => {
                let placed = target
                    .filter(|_| {
                        transfer
                            .reserved_line(world.resource::<Network>())
                            .is_some()
                    })
                    .and_then(|t| resolve_placement(world, t));
                if target.is_some() && placed.is_none()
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
                if active_vehicle(world, source) {
                    let generation = world.resource::<Network>().generations[old_line];
                    world
                        .resource_mut::<Fleet>()
                        .serviced
                        .insert(old_line, generation);
                }
                if let (Some(target), Some(mut placed)) = (target, placed) {
                    let shinkansen = world.get::<TrainMotion>(source).and_then(|m| m.shinkansen);
                    let kind = world.get::<TrainMotion>(source).and_then(|m| m.kind);
                    let motion = placed.start_motion(
                        world,
                        order_tick,
                        TrainMotion {
                            shinkansen,
                            kind,
                            ..default()
                        },
                    );
                    world
                        .entity_mut(source)
                        .remove::<(PendingTransfer, RetiringTrain)>()
                        .insert(crate::game::passengers::PassengerStop::default())
                        .insert((placed.into_bundle(), motion));
                    let generation = world.resource::<Network>().generations[target.line];
                    world
                        .resource_mut::<Fleet>()
                        .serviced
                        .insert(target.line, generation);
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

#[cfg(test)]
mod placement_clock_tests {
    use super::*;
    #[test]
    fn london_pulse_preserves_order_phase_through_activation() {
        for (order, active, eligible) in [
            (3, 3, 25),
            (23, 23, 25),
            (3, 59, 59),
            (3, 70, 75),
            (25, 25, 50),
        ] {
            assert_eq!(london_departure_tick(order, active), eligible);
        }
    }
}

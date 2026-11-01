//! Passenger demand, station queues, train capacity and transfer service.
use crate::game::{
    creative::StationDemand,
    fleet::Fleet,
    network::Network,
    pathfinding::Routing,
    random::Random,
    simulation::{RailLeg, RetiringTrain, SimulationSet, Train, TrainMotion},
    stations::{Shape, Station},
};
use bevy::prelude::*;
use std::collections::{HashMap, VecDeque};

mod demand;
mod demand_profile;

pub const TRAIN_CAPACITY: usize = 6;
pub const STATION_CAPACITY: usize = 6;

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Passenger {
    pub destination: Shape,
    pub distance: f64,
    pub waiting: f64,
    /// Platform-local clock at enqueue; materialized before boarding or saving.
    #[serde(skip)]
    waiting_since: Option<f64>,
    pub transfers: u32,
    #[serde(with = "crate::game::serialization::option_entity")]
    pub last_train: Option<Entity>,
}

impl Passenger {
    pub fn new(destination: Shape) -> Self {
        Self {
            destination,
            distance: 0.,
            waiting: 0.,
            waiting_since: None,
            transfers: 0,
            last_train: None,
        }
    }

    fn settle_waiting(mut self, clock: f64) -> Self {
        if let Some(start) = self.waiting_since.take() {
            self.waiting += clock - start;
        }
        self
    }
}

#[derive(Component, Debug, Clone, PartialEq)]
pub struct StationQueue {
    pub passengers: VecDeque<Passenger>,
    pub capacity: usize,
    pub(crate) wait_clock: f64,
}
impl Default for StationQueue {
    fn default() -> Self {
        Self {
            passengers: VecDeque::new(),
            capacity: STATION_CAPACITY,
            wait_clock: 0.,
        }
    }
}
impl StationQueue {
    pub fn overcrowded(&self) -> bool {
        self.passengers.len() > self.capacity
    }

    pub fn waiting_time(&self, passenger: &Passenger) -> f64 {
        passenger.settle_waiting(self.wait_clock).waiting
    }

    pub fn settled_passengers(&self) -> impl Iterator<Item = Passenger> + '_ {
        self.passengers
            .iter()
            .map(|p| p.settle_waiting(self.wait_clock))
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
struct WaitingIntervals {
    clock: f64,
    origins: Vec<Option<(f64, f64)>>,
}

impl<'de> serde::Deserialize<'de> for StationQueue {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct SavedQueue {
            passengers: VecDeque<Passenger>,
            capacity: usize,
            #[serde(default)]
            waiting_intervals: Option<WaitingIntervals>,
        }
        let saved = SavedQueue::deserialize(deserializer)?;
        let mut queue = Self {
            passengers: saved.passengers,
            capacity: saved.capacity,
            wait_clock: 0.,
        };
        if let Some(intervals) = saved.waiting_intervals {
            if !intervals.clock.is_finite()
                || intervals.clock < 0.
                || intervals.origins.len() != queue.passengers.len()
            {
                return Err(serde::de::Error::custom(
                    "invalid platform waiting intervals",
                ));
            }
            queue.wait_clock = intervals.clock;
            for (passenger, origin) in queue.passengers.iter_mut().zip(intervals.origins) {
                if let Some((base, start)) = origin {
                    if !base.is_finite()
                        || base < 0.
                        || !start.is_finite()
                        || start < 0.
                        || start > queue.wait_clock
                        || passenger.waiting != base + (queue.wait_clock - start)
                    {
                        return Err(serde::de::Error::custom(
                            "inconsistent passenger waiting interval",
                        ));
                    }
                    passenger.waiting = base;
                    passenger.waiting_since = Some(start);
                }
            }
        }
        Ok(queue)
    }
}

// Materialized passenger records remain readable by older saves/readers. The
// optional interval metadata also preserves floating-point evaluation order on
// resume, so an interrupted and uninterrupted campaign stay exactly identical.
impl serde::Serialize for StationQueue {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut value = serializer.serialize_struct("StationQueue", 3)?;
        let passengers = self.settled_passengers().collect::<VecDeque<_>>();
        value.serialize_field("passengers", &passengers)?;
        value.serialize_field("capacity", &self.capacity)?;
        let intervals = WaitingIntervals {
            clock: self.wait_clock,
            origins: self
                .passengers
                .iter()
                .map(|p| p.waiting_since.map(|start| (p.waiting, start)))
                .collect(),
        };
        value.serialize_field("waiting_intervals", &Some(intervals))?;
        value.end()
    }
}

#[derive(Component, Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Onboard {
    pub passengers: Vec<Passenger>,
    pub capacity: usize,
}
impl Default for Onboard {
    fn default() -> Self {
        Self {
            passengers: Vec::new(),
            capacity: TRAIN_CAPACITY,
        }
    }
}

#[derive(Resource, Debug, Default, Clone, serde::Serialize, serde::Deserialize)]
pub struct PassengerStats {
    pub generated: u64,
    pub delivered: u64,
    pub delivered_distance: f64,
    pub train_distance: f64,
    pub delivered_waiting: f64,
    pub delivered_transfers: u64,
}

impl PassengerStats {
    pub(crate) fn record_delivery(&mut self, passenger: Passenger) {
        self.delivered += 1;
        self.delivered_distance += passenger.distance;
        self.delivered_waiting += passenger.waiting;
        self.delivered_transfers += passenger.transfers as u64;
    }
}

#[derive(Resource, Clone, serde::Serialize, serde::Deserialize)]
pub struct PassengerDemand {
    pub enabled: bool,
    random: Random,
    #[serde(with = "crate::game::serialization::demand_clocks")]
    pub(crate) clocks: HashMap<(Entity, Shape), f32>,
    elapsed: f64,
}
impl PassengerDemand {
    pub(crate) fn save_valid(&self) -> bool {
        self.elapsed.is_finite()
            && self.elapsed >= 0.
            && self.clocks.values().all(|phase| (0. ..1.).contains(phase))
    }
    /// Approximate public-only scenario prior; no live latent state is copied.
    pub fn public_scenario_prior(seed: u64, elapsed: f32) -> Self {
        let mut demand = Self::seeded(seed);
        demand.elapsed = f64::from(elapsed.max(0.));
        demand
    }
    pub fn seeded(seed: u64) -> Self {
        Self {
            enabled: true,
            random: Random::seeded(seed),
            clocks: HashMap::new(),
            elapsed: 0.0,
        }
    }
}
impl Default for PassengerDemand {
    fn default() -> Self {
        Self {
            enabled: true,
            random: Random::default(),
            clocks: HashMap::new(),
            elapsed: 0.0,
        }
    }
}

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PassengerService;

/// Lifecycle observers retain invalidation across frames without a fixed tick.
/// Reading removal notifications only in FixedUpdate can miss expired events.
#[derive(Resource, Default)]
struct TopologyInvalidation {
    demand: bool,
    routing: bool,
}

pub struct PassengersPlugin;
impl Plugin for PassengersPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Fleet>()
            .init_resource::<PassengerDemand>()
            .init_resource::<demand::DemandTopology>()
            .init_resource::<TopologyInvalidation>()
            .init_resource::<PassengerStats>()
            .init_resource::<Routing>()
            .add_observer(
                |_: On<Remove<Station>>, mut dirty: ResMut<TopologyInvalidation>| {
                    dirty.demand = true;
                    dirty.routing = true;
                },
            )
            .add_observer(
                |_: On<Remove<StationDemand>>, mut dirty: ResMut<TopologyInvalidation>| {
                    dirty.demand = true;
                },
            )
            .add_observer(
                |_: On<Remove<StationQueue>>, mut dirty: ResMut<TopologyInvalidation>| {
                    dirty.demand = true;
                },
            )
            .add_observer(
                |_: On<Remove<crate::game::interchanges::Interchange>>,
                 mut dirty: ResMut<TopologyInvalidation>| {
                    dirty.routing = true;
                },
            )
            .add_systems(
                FixedUpdate,
                (
                    rebuild_routing,
                    demand::refresh_topology,
                    (demand::spawn_passengers, wait_on_platforms)
                        .chain()
                        .run_if(crate::game::state::simulation_running),
                )
                    .chain()
                    .after(crate::game::stations::StationGrowthSet)
                    .before(SimulationSet::Create),
            )
            .add_systems(
                FixedUpdate,
                (service_trains, retire_trains)
                    .chain()
                    .in_set(PassengerService)
                    .after(SimulationSet::Move)
                    .run_if(crate::game::state::simulation_running),
            );
    }
}

fn rebuild_routing(
    network: Res<Network>,
    stations: Query<(Entity, Ref<Station>)>,
    mut routing: ResMut<Routing>,
    interchanges: Query<(Entity, Ref<crate::game::interchanges::Interchange>)>,
    mut invalidation: ResMut<TopologyInvalidation>,
) {
    let removed = std::mem::take(&mut invalidation.routing);
    if network.is_changed()
        || stations.iter().any(|(_, s)| s.is_changed())
        || interchanges.iter().any(|(_, i)| i.is_added())
        || removed
    {
        let map = stations
            .iter()
            .map(|(e, s)| (e, s.shape, s.position))
            .collect::<Vec<_>>();
        *routing = Routing::build_with_interchanges(
            &network,
            &map,
            &interchanges.iter().map(|(e, _)| e).collect(),
        );
    }
}

fn wait_on_platforms(time: Res<Time<Fixed>>, mut queues: Query<&mut StationQueue>) {
    for mut queue in &mut queues {
        let changed = queue.is_changed();
        let queue = queue.bypass_change_detection();
        if changed {
            for passenger in &mut queue.passengers {
                passenger.waiting_since.get_or_insert(queue.wait_clock);
            }
        }
        queue.wait_clock += time.delta_secs_f64();
    }
}

type ServiceVehicles<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static Train,
        &'static RailLeg,
        &'static mut Onboard,
        &'static TrainMotion,
    ),
    (
        Without<RetiringTrain>,
        Without<crate::game::transfers::PendingTransfer>,
    ),
>;
fn service_trains(
    network: Res<Network>,
    facilities: Query<Entity, With<crate::game::interchanges::Interchange>>,
    mut stats: ResMut<PassengerStats>,
    traffic: Query<(
        Entity,
        &Train,
        &RailLeg,
        &crate::game::fleet::RollingStock,
        &TrainMotion,
    )>,
    mut trains: ServiceVehicles,
    mut stations: Query<(Entity, &Station, &mut StationQueue)>,
    mut cache: Local<crate::game::journeys::JourneyCache>,
) {
    // Complete destination arrivals across the whole platform snapshot before
    // publishing capacity to the planner. Query order must not hide freed seats
    // from passengers considering another train at the same station.
    for (_, train, leg, mut onboard, motion) in &mut trains {
        if train.distance > 0.001
            || motion.speed > 0.001
            || network.lines[train.line].stops.len() < 2
        {
            continue;
        }
        let Ok((_, station, mut queue)) = stations.get_mut(leg.from) else {
            continue;
        };
        if onboard
            .passengers
            .iter()
            .any(|passenger| passenger.destination == station.shape)
        {
            onboard.passengers.retain(|passenger| {
                if passenger.destination == station.shape {
                    stats.record_delivery(*passenger);
                    false
                } else {
                    true
                }
            });
        }
        // Reshaping and creative relocation can leave a rider already at their
        // destination. Complete that trip when a train services the platform;
        // the journey planner correctly refuses to board a trip with zero cost.
        if queue
            .passengers
            .iter()
            .any(|passenger| passenger.destination == station.shape)
        {
            let clock = queue.wait_clock;
            queue.passengers.retain(|passenger| {
                if passenger.destination == station.shape {
                    stats.record_delivery(passenger.settle_waiting(clock));
                    false
                } else {
                    true
                }
            });
        }
    }
    if !trains.iter().any(|(_, train, leg, onboard, motion)| {
        train.distance <= 0.001
            && motion.speed <= 0.001
            && (!onboard.passengers.is_empty()
                || stations
                    .get(leg.from)
                    .is_ok_and(|(_, _, queue)| !queue.passengers.is_empty()))
    }) {
        return;
    }
    let map = stations
        .iter()
        .map(|(entity, station, _)| (entity, station.shape, station.position))
        .collect::<Vec<_>>();
    let positions = map
        .iter()
        .map(|(entity, _, point)| (*entity, *point))
        .collect::<std::collections::HashMap<_, _>>();
    let frame = crate::game::traffic::TrafficFrame(
        traffic
            .iter()
            .map(|(entity, train, leg, stock, _)| {
                crate::game::traffic::VehiclePosition::new(entity, train, leg, stock)
            })
            .collect(),
    );
    let dwells = traffic
        .iter()
        .map(|(entity, train, _, _, _)| (entity, train.dwell))
        .collect::<std::collections::HashMap<_, _>>();
    let speeds = traffic
        .iter()
        .map(|(entity, _, _, _, motion)| (entity, motion.speed))
        .collect::<std::collections::HashMap<_, _>>();
    let holds = crate::game::departure::holds_with_limits(
        &frame,
        &network,
        |entity| positions.get(&entity).copied(),
        |entity| dwells.get(&entity).copied().unwrap_or(0.),
        |entity| speeds.get(&entity).copied().unwrap_or(0.),
        |entity| {
            traffic
                .get(entity)
                .map_or(crate::game::motion::MAX_SPEED, |(_, _, _, _, m)| {
                    m.max_speed()
                })
        },
        |entity| {
            if facilities.contains(entity) {
                crate::game::interchanges::INTERCHANGE_DWELL
            } else {
                crate::game::simulation::STATION_DWELL
            }
        },
    );
    let mut services = trains
        .iter()
        .map(|(entity, train, leg, onboard, motion)| {
            let mut service =
                crate::game::journeys::Service::new(entity, train, leg, motion, onboard);
            service.dwell = holds.get(&entity).copied().unwrap_or(train.dwell);
            service
        })
        .collect::<Vec<_>>();
    services.sort_by_key(|service| service.entity.to_bits());
    let mut platforms: HashMap<Entity, Vec<usize>> = HashMap::new();
    for (index, service) in services.iter().enumerate() {
        if service.distance <= 0.001
            && service.speed <= 0.001
            && network.lines[service.line].stops.len() >= 2
        {
            platforms.entry(service.from).or_default().push(index);
        }
    }
    let interchanges = facilities.iter().collect();
    let journeys = cache.refresh(&network, &map, &interchanges, &services);
    // Resolve all transfers before boarding anyone. An available connection
    // must not depend on which vehicle's ECS row happens to be visited first.
    for service in &services {
        if service.distance > 0.001
            || service.speed > 0.001
            || network.lines[service.line].stops.len() < 2
        {
            continue;
        }
        let Ok((_, _, leg, mut onboard, _)) = trains.get_mut(service.entity) else {
            continue;
        };
        let Ok((_, _, mut queue)) = stations.get_mut(leg.from) else {
            continue;
        };
        let mut riding = Vec::new();
        let mut transfers = Vec::new();
        for passenger in &onboard.passengers {
            if journeys.board(*service, passenger.destination) {
                riding.push(*passenger);
            } else {
                transfers.push(*passenger);
            }
        }
        if !transfers.is_empty() {
            queue.passengers.extend(transfers);
        }
        if onboard.passengers != riding {
            onboard.passengers = riding;
        }
    }
    let mut changed = false;
    for service in &mut services {
        let Ok((_, _, _, onboard, _)) = trains.get(service.entity) else {
            continue;
        };
        changed |= refresh_service_load(service, onboard);
    }
    if changed {
        journeys.refresh_services(&services);
    }
    // Allocate each station's FIFO queue across all its available vehicles.
    // Rebuild the forecast only when boarding consumes a train's final seat.
    for (station, _, mut queue) in &mut stations {
        if queue.passengers.is_empty() {
            continue;
        }
        let Some(candidates) = platforms.get(&station) else {
            continue;
        };
        if !candidates.iter().any(|index| !services[*index].full) {
            continue;
        }
        let mut boarded = false;
        let clock = queue.wait_clock;
        queue
            .bypass_change_detection()
            .passengers
            .retain(|passenger| {
                let chosen = candidates.iter().copied().find(|index| {
                    let service = services[*index];
                    !service.full && journeys.board(service, passenger.destination)
                });
                if let Some(index) = chosen {
                    let (_, _, _, mut onboard, _) = trains.get_mut(services[index].entity).unwrap();
                    let mut passenger = passenger.settle_waiting(clock);
                    if passenger
                        .last_train
                        .is_some_and(|previous| previous != services[index].entity)
                    {
                        passenger.transfers = passenger.transfers.saturating_add(1);
                    }
                    passenger.last_train = Some(services[index].entity);
                    onboard.passengers.push(passenger);
                    boarded = true;
                    if onboard.passengers.len() >= onboard.capacity {
                        refresh_service_load(&mut services[index], &onboard);
                        journeys.refresh_services(&services);
                    }
                    false
                } else {
                    true
                }
            });
        if boarded {
            queue.set_changed();
        }
    }
}

fn refresh_service_load(service: &mut crate::game::journeys::Service, onboard: &Onboard) -> bool {
    let full = onboard.passengers.len() >= onboard.capacity;
    let destinations = std::array::from_fn(|index| {
        onboard
            .passengers
            .iter()
            .any(|passenger| passenger.destination == Shape::ALL[index])
    });
    let changed = service.full != full || (full && service.unload_destinations != destinations);
    service.full = full;
    service.unload_destinations = destinations;
    changed
}

/// A deleted line finishes its occupied leg, then returns every rider to a station.
fn retire_trains(
    mut commands: Commands,
    network: Res<Network>,
    mut stats: ResMut<PassengerStats>,
    mut fleet: ResMut<Fleet>,
    trains: Query<(Entity, &Train, &RailLeg, &Onboard, Option<&RetiringTrain>)>,
    mut stations: Query<(&Station, &mut StationQueue)>,
) {
    for (entity, train, leg, onboard, retiring) in &trains {
        if (network.lines[train.line].stops.len() >= 2 && retiring.is_none()) || train.dwell <= 0.0
        {
            continue;
        }
        let at = if train.distance < 0.001 {
            leg.from
        } else {
            leg.to
        };
        if let Ok((station, mut queue)) = stations.get_mut(at) {
            for passenger in &onboard.passengers {
                if passenger.destination == station.shape {
                    stats.record_delivery(*passenger);
                } else {
                    queue.passengers.push_back(*passenger);
                }
            }
        }
        if retiring.is_some_and(|r| r.redeploy) || network.lines[train.line].stops.len() < 2 {
            fleet.serviced.remove(&train.line);
        }
        commands.entity(entity).despawn();
    }
}

#[cfg(test)]
mod tests;

impl StationQueue {
    pub fn from_passengers(
        passengers: std::collections::VecDeque<Passenger>,
        capacity: usize,
    ) -> Self {
        Self {
            passengers,
            capacity,
            ..Default::default()
        }
    }
}

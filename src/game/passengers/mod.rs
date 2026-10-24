//! Passenger demand, station queues, train capacity and transfer service.
use crate::game::{
    fleet::Fleet,
    network::Network,
    pathfinding::Routing,
    random::Random,
    simulation::{RailLeg, RetiringTrain, SimulationSet, Train, TrainMotion},
    stations::{Shape, Station},
};
use bevy::prelude::*;
use std::collections::{HashMap, VecDeque};

mod demand_profile;

pub const TRAIN_CAPACITY: usize = 6;
pub const STATION_CAPACITY: usize = 6;

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Passenger {
    pub destination: Shape,
    pub distance: f64,
    pub waiting: f64,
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
            transfers: 0,
            last_train: None,
        }
    }
}

#[derive(Component, Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct StationQueue {
    pub passengers: VecDeque<Passenger>,
    pub capacity: usize,
}
impl Default for StationQueue {
    fn default() -> Self {
        Self {
            passengers: VecDeque::new(),
            capacity: STATION_CAPACITY,
        }
    }
}
impl StationQueue {
    pub fn overcrowded(&self) -> bool {
        self.passengers.len() > self.capacity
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
    elapsed: f32,
}
impl PassengerDemand {
    pub(crate) fn save_valid(&self) -> bool {
        self.elapsed.is_finite()
            && self.elapsed >= 0.
            && self.clocks.values().all(|phase| (0. ..1.).contains(phase))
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

pub struct PassengersPlugin;
impl Plugin for PassengersPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Fleet>()
            .init_resource::<PassengerDemand>()
            .init_resource::<PassengerStats>()
            .init_resource::<Routing>()
            .add_systems(
                FixedUpdate,
                (rebuild_routing, spawn_passengers, wait_on_platforms)
                    .chain()
                    .after(crate::game::stations::StationGrowthSet)
                    .before(SimulationSet::Create)
                    .run_if(crate::game::state::simulation_running),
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
) {
    if network.is_changed()
        || stations.iter().any(|(_, s)| s.is_changed())
        || interchanges.iter().any(|(_, i)| i.is_added())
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
        // Statistical metadata does not change the visible queue slots.
        for passenger in &mut queue.bypass_change_detection().passengers {
            passenger.waiting += time.delta_secs_f64();
        }
    }
}

fn spawn_passengers(
    time: Res<Time<Fixed>>,
    mut demand: ResMut<PassengerDemand>,
    mut stats: ResMut<PassengerStats>,
    mut stations: Query<(
        Entity,
        &Station,
        &mut StationQueue,
        Option<&crate::game::creative::StationDemand>,
    )>,
) {
    if !demand.enabled {
        return;
    }
    demand.elapsed += time.delta_secs();
    // Each origin/destination type keeps its rate when a new type appears.
    // Values remain our calibration; two eligible types give the prior baseline.
    let interval = (16.2 - demand.elapsed / 25.).max(3.9);
    let mut map = stations
        .iter()
        .map(|(entity, station, _, setting)| {
            (
                entity,
                station.shape,
                setting.copied().unwrap_or_default().weight(),
            )
        })
        .collect::<Vec<_>>();
    map.sort_by_key(|(entity, _, _)| entity.to_bits());
    // Missing rare shapes must not trigger a city-wide scan for every origin.
    let available =
        Shape::ALL.map(|destination| map.iter().any(|(_, shape, _)| *shape == destination));
    demand
        .clocks
        .retain(|(entity, _), _| stations.contains(*entity));
    let delta = time.delta_secs();
    for &(origin, shape, weight) in &map {
        if weight == 0 {
            continue;
        }
        for (index, destination) in Shape::ALL.into_iter().enumerate() {
            if !available[index] || !demand_profile::allows(shape, destination) {
                continue;
            }
            let key = (origin, destination);
            if !demand.clocks.contains_key(&key) {
                let phase = demand.random.unit() * 0.5;
                demand.clocks.insert(key, phase);
            }
            let phase = demand.clocks.get_mut(&key).unwrap();
            *phase += delta * weight as f32 / interval;
            let births = phase.floor() as usize;
            *phase -= births as f32;
            if births > 0
                && let Ok((_, _, mut queue, _)) = stations.get_mut(origin)
            {
                queue
                    .passengers
                    .extend(std::iter::repeat_n(Passenger::new(destination), births));
                stats.generated += births as u64;
            }
        }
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
            queue.passengers.retain(|passenger| {
                if passenger.destination == station.shape {
                    stats.record_delivery(*passenger);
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
    let holds = crate::game::departure::holds(
        &frame,
        &network,
        |entity| positions.get(&entity).copied(),
        |entity| dwells.get(&entity).copied().unwrap_or(0.),
        |entity| speeds.get(&entity).copied().unwrap_or(0.),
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
    let mut journeys =
        crate::game::journeys::Journeys::build(&network, &map, &interchanges, &services);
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
        journeys = crate::game::journeys::Journeys::build(&network, &map, &interchanges, &services);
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
                    let mut passenger = *passenger;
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
                        journeys = crate::game::journeys::Journeys::build(
                            &network,
                            &map,
                            &interchanges,
                            &services,
                        );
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

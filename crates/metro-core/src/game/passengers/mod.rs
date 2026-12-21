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
mod service;
pub use service::{
    DEPARTURE_DELAY_SECONDS, PASSENGER_SERVICE_SECONDS, PassengerEventKind, PassengerServiceEvent,
    PassengerStop, PendingService, ServicePhase,
};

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
    /// Railcar ownership stays stable when other riders leave the train.
    pub unit: Option<usize>,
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
            unit: None,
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
    pub(crate) fn begin_waiting(&mut self) {
        for passenger in &mut self.passengers {
            passenger.waiting_since.get_or_insert(self.wait_clock);
        }
    }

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
            waiting_intervals: Option<WaitingIntervals>,
        }
        let saved = SavedQueue::deserialize(deserializer)?;
        let mut queue = Self {
            passengers: saved.passengers,
            capacity: saved.capacity,
            wait_clock: 0.,
        };
        let intervals = saved
            .waiting_intervals
            .ok_or_else(|| serde::de::Error::missing_field("waiting_intervals"))?;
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
        Ok(queue)
    }
}

// Save both elapsed waiting time and its clock origin so resumed queues accumulate
// time in the same floating-point order as uninterrupted queues.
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

impl Onboard {
    pub(crate) fn destinations(&self) -> [bool; 10] {
        let mut destinations = [false; 10];
        for passenger in &self.passengers {
            destinations[passenger.destination as usize] = true;
        }
        destinations
    }

    pub fn unit_count(&self) -> usize {
        self.capacity / TRAIN_CAPACITY
    }

    pub fn unit_passengers(&self, unit: usize) -> impl Iterator<Item = &Passenger> {
        self.passengers
            .iter()
            .enumerate()
            .filter(move |(index, passenger)| {
                passenger.unit.unwrap_or(index / TRAIN_CAPACITY) == unit
            })
            .map(|(_, passenger)| passenger)
    }

    /// Historical passengers without a unit use their original six-seat block.
    pub(crate) fn valid_seating(&self) -> bool {
        let mut loads = HashMap::new();
        self.passengers
            .iter()
            .enumerate()
            .all(|(index, passenger)| {
                let unit = passenger.unit.unwrap_or(index / TRAIN_CAPACITY);
                let count = loads.entry(unit).or_insert(0);
                *count += 1;
                unit < self.unit_count() && *count <= TRAIN_CAPACITY
            })
    }

    /// Assign unseated passengers to the first available railcar and preserve occupied seats.
    pub fn assign_units(&mut self) {
        let mut loads = vec![0usize; self.unit_count()];
        for passenger in &mut self.passengers {
            if let Some(unit) = passenger.unit
                && let Some(load) = loads.get_mut(unit)
                && *load < TRAIN_CAPACITY
            {
                *load += 1;
            } else {
                passenger.unit = None;
            }
        }
        let mut seats = loads
            .iter()
            .enumerate()
            .flat_map(|(unit, load)| std::iter::repeat_n(unit, TRAIN_CAPACITY - load));
        for passenger in self.passengers.iter_mut().filter(|p| p.unit.is_none()) {
            passenger.unit = seats.next();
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
    pub(crate) elapsed: f64,
    pub(crate) calendar: demand::DemandCalendar,
}
impl PassengerDemand {
    pub(crate) fn save_valid(&self) -> bool {
        self.elapsed.is_finite()
            && self.elapsed >= 0.
            && self.calendar.save_valid()
            && self.clocks.values().all(|phase| (0. ..1.).contains(phase))
    }
    /// Approximate public-only scenario prior; no live latent state is copied.
    pub fn public_scenario_prior(seed: u64, elapsed: f64) -> Self {
        let mut demand = Self::seeded(seed);
        demand.elapsed = elapsed.max(0.);
        demand
    }
    pub fn seeded(seed: u64) -> Self {
        Self {
            enabled: true,
            random: Random::seeded(seed),
            clocks: HashMap::new(),
            elapsed: 0.0,
            calendar: Default::default(),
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
            calendar: Default::default(),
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
            .add_message::<PassengerServiceEvent>()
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
                (service::service_trains, retire_trains)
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
            queue.begin_waiting();
        }
        queue.wait_clock += time.delta_secs_f64();
    }
}

type RetiringVehicles<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static Train,
        &'static Onboard,
        &'static PassengerStop,
        Option<&'static RetiringTrain>,
        Option<&'static crate::game::transfers::PendingTransfer>,
    ),
>;

/// A deleted line finishes its occupied leg, then returns every rider to a station.
fn retire_trains(
    mut commands: Commands,
    network: Res<Network>,
    mut fleet: ResMut<Fleet>,
    trains: RetiringVehicles,
) {
    let mut retirements = Vec::new();
    for (entity, train, onboard, stop, retiring, pending) in &trains {
        let active = train.route(&network).is_some();
        if (active && retiring.is_none())
            // An order issued before closure can have a destination on a
            // surviving line. Resolve that handoff after the final unload.
            || pending.is_some()
            || !onboard.passengers.is_empty()
            || stop.phase != ServicePhase::Ready
        {
            continue;
        }
        let redeploy = active && retiring.is_some_and(|r| r.redeploy);
        retirements.push((entity, redeploy.then_some(train.line)));
    }
    retirements.sort_by_key(|(id, _)| id.to_bits());
    for (entity, line) in retirements {
        if let Some(line) = line {
            fleet.serviced.remove(&line);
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

#[cfg(test)]
mod onboard_units_tests {
    use super::*;

    #[test]
    fn destination_mask_uses_the_same_shape_order_as_boarding() {
        for destination in Shape::ALL {
            let onboard = Onboard {
                passengers: vec![Passenger::new(destination); 3],
                capacity: TRAIN_CAPACITY,
            };
            assert_eq!(onboard.destinations(), Shape::ALL.map(|s| s == destination));
        }
    }

    #[test]
    fn unseated_passengers_fill_railcars_in_order() {
        let mut onboard = Onboard {
            passengers: vec![Passenger::new(Shape::Circle); 12],
            capacity: 12,
        };
        assert_eq!(onboard.unit_count(), 2);
        assert_eq!(onboard.unit_passengers(0).count(), 6);
        assert_eq!(onboard.unit_passengers(1).count(), 6);
        onboard.assign_units();
        assert_eq!(onboard.unit_passengers(0).count(), 6);
        assert_eq!(onboard.unit_passengers(1).count(), 6);
        assert!(onboard.passengers[..6].iter().all(|p| p.unit == Some(0)));
        assert!(onboard.passengers[6..].iter().all(|p| p.unit == Some(1)));
    }

    #[test]
    fn ownership_survives_unloading_and_fills_existing_vacancies() {
        let mut onboard = Onboard {
            passengers: vec![Passenger::new(Shape::Square); 12],
            capacity: 12,
        };
        onboard.assign_units();
        onboard.passengers.drain(..4);
        assert_eq!(onboard.unit_passengers(0).count(), 2);
        assert_eq!(onboard.unit_passengers(1).count(), 6);
        let mut unassigned = Passenger::new(Shape::Triangle);
        unassigned.unit = Some(9);
        onboard.passengers.push(unassigned);
        onboard.passengers.push(Passenger::new(Shape::Circle));
        onboard.assign_units();
        assert_eq!(onboard.unit_passengers(0).count(), 4);
        assert_eq!(onboard.unit_passengers(1).count(), 6);
        assert!(onboard.passengers[2..8].iter().all(|p| p.unit == Some(1)));
        let saved = serde_json::to_string(&onboard).unwrap();
        let restored: Onboard = serde_json::from_str(&saved).unwrap();
        assert_eq!(restored, onboard);
    }
}

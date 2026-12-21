//! Periodic train forecasts and time-dependent passenger journey selection.
use crate::game::{
    motion::Profile,
    network::{Line, Network},
    simulation::{RailLeg, Train, TrainMotion, next_stop},
    stations::Shape,
};
use bevy::{ecs::entity::EntityHashMap, platform::collections::HashMap, prelude::*};
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashSet},
};
#[derive(Clone, Copy)]
pub(crate) struct Service {
    pub entity: Entity,
    pub line: usize,
    pub direction: i8,
    pub active_link: bool,
    pub from: Entity,
    pub to: Entity,
    pub distance: f32,
    pub dwell: f32,
    pub length: f32,
    pub speed: f32,
    pub vehicle: crate::game::motion::VehicleDefinition,
    pub full: bool,
    pub unload_destinations: [bool; 10],
    pub load: usize,
}
impl Service {
    pub fn new(
        network: &Network,
        entity: Entity,
        train: &Train,
        leg: &RailLeg,
        motion: &TrainMotion,
        onboard: &crate::game::passengers::Onboard,
    ) -> Self {
        Self {
            entity,
            line: train.line,
            direction: train.direction,
            active_link: train.serves_leg(network, leg),
            from: leg.from,
            to: leg.to,
            distance: train.distance,
            dwell: train.dwell,
            length: leg.path.length(),
            speed: motion.speed,
            vehicle: motion.definition(),
            full: onboard.passengers.len() >= onboard.capacity,
            unload_destinations: onboard.destinations(),
            load: onboard.passengers.len(),
        }
    }

    fn travel_time(self, distance: f32, speed: f32) -> f32 {
        Profile::with_vehicle(distance, speed, true, self.vehicle).duration()
    }
    pub fn arrival(self) -> f32 {
        self.dwell + self.travel_time((self.length - self.distance).max(0.), self.speed)
    }
}
#[derive(Clone, Copy)]
#[cfg_attr(test, derive(Debug, PartialEq))]
struct Ride {
    arrival_slot: usize,
    train: Entity,
    to: Entity,
    departure: f32,
    travel: f32,
    period: Option<f32>,
    full_initial: bool,
    no_known_vacancy: bool,
}
impl Ride {
    fn departure_after(self, ready: f32, continuing: bool) -> Option<f32> {
        if self.no_known_vacancy && !continuing {
            return None;
        }
        let mut departure = self.departure;
        if departure + 0.0001 < ready {
            departure += ((ready - departure) / self.period?).ceil() * self.period?;
        }
        if self.full_initial && !continuing && (departure - self.departure).abs() < 0.0001 {
            departure += self.period?;
        }
        (departure.is_finite() && departure + 0.0001 >= ready).then_some(departure)
    }
}

#[derive(PartialEq)]
struct RouteKey {
    line: usize,
    from: Entity,
    to: Entity,
    direction: i8,
    length_bits: u32,
    vehicle: crate::game::motion::VehicleDefinition,
    active_link: bool,
}

struct ForecastLeg {
    destination_index: usize,
    from: Entity,
    to: Entity,
    shape: Option<Shape>,
    travel: f32,
    boardable: bool,
}

/// Only the stop sequence and rest-to-rest times survive between forecasts.
#[derive(Default)]
struct ForecastRoute {
    key: Option<RouteKey>,
    legs: Vec<ForecastLeg>,
    cycle_start: Option<usize>,
}

impl ForecastRoute {
    fn refresh(
        &mut self,
        service: &Service,
        line: &Line,
        lengths: &HashMap<(usize, Entity, Entity), f32>,
        shapes: &EntityHashMap<Shape>,
        visits: &mut HashMap<(Entity, Entity, i8), usize>,
    ) {
        let key = RouteKey {
            line: service.line,
            from: service.from,
            to: service.to,
            direction: service.direction,
            length_bits: service.length.to_bits(),
            vehicle: service.vehicle,
            active_link: service.active_link,
        };
        if self.key.as_ref() == Some(&key) {
            return;
        }
        self.key = Some(key);
        self.legs.clear();
        self.cycle_start = None;
        visits.clear();
        let (mut from, mut to) = (service.from, service.to);
        let mut direction = service.direction;
        let mut length = service.length;
        for depth in 0..=line.stops.len() * 2 + 2 {
            if let Some(index) = visits.insert((from, to, direction), depth) {
                self.cycle_start = Some(index);
                break;
            }
            // An edited-out leg still takes time, but offers no departure.
            let boardable = depth > 0
                || (service.active_link && lengths.contains_key(&(service.line, from, to)));
            self.legs.push(ForecastLeg {
                destination_index: line
                    .stops
                    .iter()
                    .position(|id| *id == to)
                    .unwrap_or(line.stops.len()),
                from,
                to,
                shape: shapes.get(&from).copied(),
                travel: service.travel_time(length, 0.),
                boardable,
            });
            from = to;
            let Some(next) = next_stop(line, from, &mut direction) else {
                break;
            };
            to = next;
            let Some(&next_length) = lengths.get(&(service.line, from, to)) else {
                break;
            };
            if !next_length.is_finite() {
                break;
            }
            length = next_length;
        }
    }
}

pub(crate) struct Journeys {
    rides: EntityHashMap<Vec<Ride>>,
    shapes: EntityHashMap<Shape>,
    platforms: EntityHashMap<usize>,
    // Fixed topology for this service step; capacity changes only refresh rides.
    lines: [Line; 7],
    interchanges: HashSet<Entity>,
    lengths: HashMap<(usize, Entity, Entity), f32>,
    slots: usize,
    searches: [SearchScratch; 2],
    decisions: EntityHashMap<[Option<bool>; 10]>,
    routes: Vec<ForecastRoute>,
    visits: HashMap<(Entity, Entity, i8), usize>,
    forecast: Vec<(Entity, Ride)>,
}

/// Topology survives fixed ticks; live times and seat availability never do.
/// Comparing the complete input also handles removals, restores and creative edits.
#[derive(Default)]
pub(crate) struct JourneyCache {
    stations: Vec<(Entity, Shape, Vec2)>,
    unlocked: usize,
    journeys: Option<Journeys>,
}
impl JourneyCache {
    #[cfg(test)]
    pub fn refresh(
        &mut self,
        network: &Network,
        stations: &[(Entity, Shape, Vec2)],
        interchanges: &HashSet<Entity>,
        services: &[Service],
    ) -> &mut Journeys {
        self.refresh_with_queues(network, stations, interchanges, services, &[])
    }
    pub fn refresh_with_queues(
        &mut self,
        network: &Network,
        stations: &[(Entity, Shape, Vec2)],
        interchanges: &HashSet<Entity>,
        services: &[Service],
        queues: &[(Entity, usize)],
    ) -> &mut Journeys {
        let rebuild = self.unlocked != network.unlocked
            || self.stations != stations
            || self.journeys.as_ref().is_none_or(|journeys| {
                journeys.lines != network.lines || journeys.interchanges != *interchanges
            });
        if rebuild {
            self.stations.clear();
            self.stations.extend_from_slice(stations);
            self.unlocked = network.unlocked;
            self.journeys = Some(Journeys::build(network, stations, interchanges, &[]));
        }
        let journeys = self.journeys.as_mut().unwrap();
        journeys.platforms.clear();
        journeys.platforms.extend(queues.iter().copied());
        journeys.refresh_services(services);
        journeys
    }
}

type SearchEntry = Reverse<(u32, Entity, Option<Entity>, usize)>;

/// Only resume a frontier within the same immutable timetable.
/// Train identity is part of the state because staying aboard avoids transfer risk.
#[derive(Default)]
struct SearchScratch {
    origin: Option<(Entity, Option<Entity>, u32)>,
    frontier: BinaryHeap<SearchEntry>,
    distances: Vec<f32>,
    arrivals: [Option<f32>; 10],
}

impl SearchScratch {
    fn start(&mut self, slots: usize, (station, aboard): (Entity, Option<Entity>), ready: f32) {
        self.origin = Some((station, aboard, ready.to_bits()));
        self.frontier.clear();
        self.frontier
            .push(Reverse((ready.to_bits(), station, aboard, 0)));
        self.distances.clear();
        self.distances.resize(slots, f32::INFINITY);
        self.distances[0] = ready;
        self.arrivals.fill(None);
    }

    fn until(
        &mut self,
        origin: (Entity, Option<Entity>),
        destination: Shape,
        shapes: &EntityHashMap<Shape>,
        rides: &EntityHashMap<Vec<Ride>>,
    ) -> f32 {
        let Self {
            frontier,
            distances,
            arrivals,
            ..
        } = self;
        if let Some(cost) = arrivals[destination as usize] {
            return cost;
        }
        while let Some(&Reverse((time, station, aboard, slot))) = frontier.peek() {
            let time = f32::from_bits(time);
            if distances[slot] < time {
                frontier.pop();
                continue;
            }
            if let Some(&shape) = shapes.get(&station) {
                arrivals[shape as usize].get_or_insert(time);
                if shape == destination {
                    return time;
                }
            }
            // The target stays at the head so another destination can
            // continue from it in the original order, including equal ETAs.
            frontier.pop();
            for ride in rides.get(&station).into_iter().flatten() {
                let continuing = aboard == Some(ride.train);
                // Future transfers need a safety margin; staying aboard has no connection risk.
                let ready = time
                    + if aboard.is_some() && !continuing {
                        time * 0.1
                    } else {
                        0.
                    };
                if let Some(departure) = ride.departure_after(ready, continuing) {
                    let arrival = departure + ride.travel;
                    if !arrival.is_finite() {
                        continue;
                    }
                    // Returning to the initial train and station must compare
                    // against the original ready time, including on loops.
                    let slot = if origin == (ride.to, Some(ride.train)) {
                        0
                    } else {
                        ride.arrival_slot
                    };
                    let best = &mut distances[slot];
                    if arrival < *best {
                        *best = arrival;
                        frontier.push(Reverse((
                            arrival.to_bits(),
                            ride.to,
                            Some(ride.train),
                            slot,
                        )));
                    }
                }
            }
        }
        for cost in arrivals {
            cost.get_or_insert(f32::INFINITY);
        }
        f32::INFINITY
    }
}

impl Journeys {
    pub fn build(
        network: &Network,
        stations: &[(Entity, Shape, Vec2)],
        interchanges: &HashSet<Entity>,
        services: &[Service],
    ) -> Self {
        let positions = stations
            .iter()
            .map(|(entity, _, point)| (*entity, *point))
            .collect::<EntityHashMap<_>>();
        let layout = crate::game::tracks::TrackLayout::new(network, |entity| {
            positions.get(&entity).copied()
        });
        let mut lengths = HashMap::new();
        for (index, line) in network.lines.iter().enumerate() {
            for (from, to) in line.connections() {
                for (a, b) in [(from, to), (to, from)] {
                    lengths.insert(
                        (index, a, b),
                        layout.length_for(index, a, b).unwrap_or(f32::INFINITY),
                    );
                }
            }
        }
        let shapes = stations
            .iter()
            .map(|(entity, shape, _)| (*entity, *shape))
            .collect::<EntityHashMap<_>>();
        let mut journeys = Self {
            rides: EntityHashMap::new(),
            shapes,
            platforms: EntityHashMap::new(),
            lines: network.lines.clone(),
            interchanges: interchanges.clone(),
            lengths,
            slots: 0,
            searches: Default::default(),
            decisions: EntityHashMap::new(),
            routes: Vec::new(),
            visits: HashMap::new(),
            forecast: Vec::new(),
        };
        journeys.refresh_services(services);
        journeys
    }

    /// Refresh availability within the same immutable network/station snapshot.
    /// Previously solved choices must be invalidated when a seat is freed or taken.
    pub fn refresh_services(&mut self, services: &[Service]) {
        // Keep each station's allocation when only seat availability changes.
        for rides in self.rides.values_mut() {
            rides.clear();
        }
        for search in &mut self.searches {
            search.origin = None;
        }
        self.decisions.clear();
        self.routes
            .resize_with(services.len(), ForecastRoute::default);
        let forecast = &mut self.forecast;
        // Reserve slot zero for the query origin. Each train gets one block
        // of stop indices, including a spare for a leg retired after an edit.
        let mut slots = 1;
        for (service, route) in services.iter().zip(&mut self.routes) {
            if !service.dwell.is_finite() {
                continue;
            }
            let Some(line) = self
                .lines
                .get(service.line)
                .filter(|line| line.stops.len() >= 2)
            else {
                continue;
            };
            route.refresh(service, line, &self.lengths, &self.shapes, &mut self.visits);
            let offset = slots;
            slots += line.stops.len() + 1;
            // Future demand is unknown: assume service at future stations.
            // The current approach uses the actual velocity, including braking.
            let mut departure = service.arrival() - route.legs[0].travel;
            let mut full = service.full;
            let mut cycle = None;
            forecast.clear();
            for (depth, leg) in route.legs.iter().enumerate() {
                if route.cycle_start == Some(depth) {
                    cycle = Some((forecast.len(), departure));
                }
                if full
                    && leg
                        .shape
                        .is_some_and(|shape| service.unload_destinations[shape as usize])
                {
                    full = false;
                }
                if leg.boardable {
                    forecast.push((
                        leg.from,
                        Ride {
                            arrival_slot: offset + leg.destination_index,
                            train: service.entity,
                            to: leg.to,
                            departure,
                            travel: leg.travel,
                            period: None,
                            full_initial: full,
                            no_known_vacancy: false,
                        },
                    ));
                }
                // Native Train.EstimatedTimeAtStation is intentionally a coarse
                // forecast. Actual platform work is timed per passenger and its
                // remaining time is already carried by service.dwell above.
                let queue = if depth < 2 {
                    self.platforms.get(&leg.to).copied().unwrap_or(0)
                } else {
                    0
                };
                let dwell = forecast_loading_delay(depth + 1, queue + service.load);
                departure += leg.travel + dwell;
            }
            if let Some((index, previous)) = cycle {
                let period = departure - previous;
                if period > 0.001 {
                    for (_, ride) in &mut forecast[index..] {
                        ride.period = Some(period);
                    }
                }
            }
            if full {
                // Repeating a timetable does not by itself create seats. A later
                // live snapshot can release this restriction after a transfer.
                for (_, ride) in forecast.iter_mut() {
                    ride.no_known_vacancy = true;
                }
            }
            for (from, ride) in forecast.drain(..) {
                self.rides.entry(from).or_default().push(ride);
            }
        }
        self.slots = slots;
    }

    #[cfg(test)]
    fn earliest(
        &mut self,
        station: Entity,
        aboard: Option<Entity>,
        ready: f32,
        destination: Shape,
    ) -> f32 {
        let origin = (station, aboard);
        let mut fresh = SearchScratch::default();
        fresh.start(self.slots, origin, ready);
        fresh.until(origin, destination, &self.shapes, &self.rides)
    }

    fn cost(
        &mut self,
        station: Entity,
        aboard: Option<Entity>,
        ready: f32,
        destination: Shape,
    ) -> f32 {
        let origin = (station, aboard);
        // Boarding compares riding this train with waiting at its origin.
        // Keep those two frontiers independent and bound storage even for a
        // large number of trains, stations and prospective arrival times.
        let search = &mut self.searches[usize::from(aboard.is_some())];
        if search.origin != Some((station, aboard, ready.to_bits())) {
            search.start(self.slots, origin, ready);
        }
        search.until(origin, destination, &self.shapes, &self.rides)
    }

    fn offers_departure(&self, service: Service) -> bool {
        service.active_link
            && service.dwell.is_finite()
            && self
                .lengths
                .contains_key(&(service.line, service.from, service.to))
    }

    pub fn board(&mut self, service: Service, destination: Shape) -> bool {
        if !self.offers_departure(service) {
            return false;
        }
        let index = destination as usize;
        if let Some(decision) = self
            .decisions
            .get(&service.entity)
            .and_then(|row| row[index])
        {
            return decision;
        }
        let arrival = service.dwell + service.travel_time(service.length, service.speed);
        let riding = self.cost(service.to, Some(service.entity), arrival, destination);
        let decision =
            riding.is_finite() && riding <= self.cost(service.from, None, 0., destination) + 0.02;
        self.decisions.entry(service.entity).or_default()[index] = Some(decision);
        decision
    }

    /// A retained boarding commitment only needs a viable route after edits;
    /// comparing its own growing service delay with alternatives can oscillate.
    pub fn can_reach(&mut self, service: Service, destination: Shape) -> bool {
        if !self.offers_departure(service) {
            return false;
        }
        let arrival = service.dwell + service.travel_time(service.length, service.speed);
        self.cost(service.to, Some(service.entity), arrival, destination)
            .is_finite()
    }

    /// The precise ready time distinguishes a prospective visit from the current departure.
    pub fn would_board(&mut self, service: Service, ready: f32, destination: Shape) -> bool {
        if !self.offers_departure(service) {
            return false;
        }
        let arrival = service.dwell + service.travel_time(service.length, 0.);
        let riding = self.cost(service.to, Some(service.entity), arrival, destination);
        riding.is_finite() && riding <= self.cost(service.from, None, ready, destination) + 0.02
    }
}

/// Predict loading from queue and occupancy at the first two stops.
/// More distant stops use the full loading cost.
pub(crate) fn forecast_loading_delay(depth: usize, passengers: usize) -> f32 {
    let factor = if depth > 2 {
        1.
    } else {
        match passengers {
            0 => 0.,
            1 => 0.25,
            2 | 3 => 0.5,
            _ => 1.,
        }
    };
    3.5 * factor
}

#[cfg(test)]
mod tests;

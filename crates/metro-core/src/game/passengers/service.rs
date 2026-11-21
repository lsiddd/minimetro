//! Passenger service is simulation state: glyphs, score and capacity change only
//! when an individual operation completes. No passenger is held outside its owner.
use super::*;
use crate::game::{fleet::RollingStock, state::GameClock, transfers::PendingTransfer};

/// 25 frames at 60 Hz; measured London events differ by 0.4167 seconds (± one frame).
pub const PASSENGER_SERVICE_SECONDS: f32 = 25. / 60.;
/// A release delay follows service, rather than replacing the service itself.
pub const DEPARTURE_DELAY_SECONDS: f32 = 0.8;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ServicePhase {
    #[default]
    Idle,
    Unloading,
    Transferring,
    Boarding,
    Departing,
    Ready,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PassengerEventKind {
    Delivered,
    Transferred,
    Boarded,
}

#[derive(Message, Debug, Clone, Copy)]
pub struct PassengerServiceEvent {
    pub train: Entity,
    pub line: usize,
    pub station: Entity,
    pub passenger: Passenger,
    pub kind: PassengerEventKind,
    pub at: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PendingService {
    pub phase: ServicePhase,
    pub index: usize,
    pub destination: Shape,
    pub platform_delivery: bool,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Withdrawal {
    /// None withdraws the locomotive; Some(index) unloads just that carriage.
    pub carriage: Option<usize>,
    pub passengers: Vec<Passenger>,
}

#[derive(Component, Debug, Default, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PassengerStop {
    #[serde(with = "crate::game::serialization::option_entity")]
    pub station: Option<Entity>,
    pub phase: ServicePhase,
    pub pending: Option<PendingService>,
    pub remaining: f32,
    pub withdrawal: Option<Withdrawal>,
    #[serde(default)]
    pub first_pickup_recorded: bool,
    /// Destinations selected together before their loading time affects the ETA.
    /// Passengers remain in the live FIFO queue until their individual event.
    #[serde(default)]
    pub boarding: [usize; 10],
    #[serde(default = "default_interval")]
    pub interval: f32,
}

fn default_interval() -> f32 {
    PASSENGER_SERVICE_SECONDS
}

impl PassengerStop {
    pub fn holds_at(&self, station: Entity) -> bool {
        self.station == Some(station)
            && !matches!(self.phase, ServicePhase::Idle | ServicePhase::Ready)
    }

    pub fn relieving_queue(&self) -> bool {
        self.pending
            .is_some_and(|p| p.phase == ServicePhase::Boarding)
    }

    pub(crate) fn matches_onboard(&self, onboard: &Onboard) -> bool {
        let Some(withdrawal) = &self.withdrawal else {
            return true;
        };
        let key = |p: &Passenger| {
            (
                p.destination,
                p.distance.to_bits(),
                p.waiting.to_bits(),
                p.transfers,
                p.last_train,
                p.unit,
            )
        };
        let mut owned = HashMap::new();
        for p in &onboard.passengers {
            *owned.entry(key(p)).or_insert(0usize) += 1;
        }
        for p in &withdrawal.passengers {
            let Some(count) = owned.get_mut(&key(p)) else {
                return false;
            };
            if *count == 0 {
                return false;
            }
            *count -= 1;
        }
        true
    }

    pub(crate) fn save_valid(&self) -> bool {
        self.boarding.iter().all(|count| *count <= 1_000_000)
            && self.interval.is_finite()
            && (0. ..=PASSENGER_SERVICE_SECONDS + 0.001).contains(&self.interval)
            && self.remaining.is_finite()
            && (0. ..=DEPARTURE_DELAY_SECONDS + 0.001).contains(&self.remaining)
            && self.pending.is_none_or(|p| p.index < 1_000_000)
            && self.withdrawal.as_ref().is_none_or(|w| {
                w.passengers.len() <= 1_000_000
                    && w.passengers.iter().all(|p| {
                        p.distance.is_finite()
                            && p.distance >= 0.
                            && p.waiting.is_finite()
                            && p.waiting >= 0.
                    })
            })
    }
}

type Vehicles<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static mut Train,
        &'static RailLeg,
        &'static mut Onboard,
        &'static TrainMotion,
        &'static RollingStock,
        &'static mut PassengerStop,
        Option<&'static RetiringTrain>,
        Option<&'static PendingTransfer>,
    ),
>;

fn operation(
    onboard: &Onboard,
    queue: &StationQueue,
    shape: Shape,
    stop: &PassengerStop,
    withdrawing: bool,
    service: crate::game::journeys::Service,
    journeys: &mut crate::game::journeys::Journeys,
) -> Option<PendingService> {
    operation_for_unit(
        onboard,
        queue,
        shape,
        stop,
        withdrawing,
        (service, None),
        journeys,
    )
}

fn operation_for_unit(
    onboard: &Onboard,
    queue: &StationQueue,
    shape: Shape,
    stop: &PassengerStop,
    withdrawing: bool,
    selection: (crate::game::journeys::Service, Option<usize>),
    journeys: &mut crate::game::journeys::Journeys,
) -> Option<PendingService> {
    let (service, unit) = selection;
    let unit_matches = |index: usize| {
        unit.is_none_or(|unit| {
            onboard.passengers[index]
                .unit
                .unwrap_or(index / TRAIN_CAPACITY)
                == unit
        })
    };
    let pending = |phase, index, destination, platform_delivery| PendingService {
        phase,
        index,
        destination,
        platform_delivery,
    };
    if let Some(index) = onboard
        .passengers
        .iter()
        .enumerate()
        .position(|(index, p)| unit_matches(index) && p.destination == shape)
    {
        return Some(pending(ServicePhase::Unloading, index, shape, false));
    }
    // Creative reshaping can leave a completed destination on the platform.
    if !withdrawing
        && unit.is_none_or(|u| u == 0)
        && let Some(index) = queue.passengers.iter().position(|p| p.destination == shape)
    {
        return Some(pending(ServicePhase::Unloading, index, shape, true));
    }
    if let Some(index) = onboard
        .passengers
        .iter()
        .enumerate()
        .position(|(index, p)| {
            if !unit_matches(index) {
                return false;
            }
            if let Some(withdrawal) = &stop.withdrawal {
                withdrawal.passengers.contains(p)
            } else {
                withdrawing
                    || (!stop.first_pickup_recorded && !journeys.board(service, p.destination))
            }
        })
    {
        return Some(pending(
            ServicePhase::Transferring,
            index,
            onboard.passengers[index].destination,
            false,
        ));
    }
    if withdrawing
        || onboard.passengers.len() >= onboard.capacity
        || unit.is_some_and(|unit| onboard.unit_passengers(unit).count() >= TRAIN_CAPACITY)
    {
        return None;
    }
    // A forecast changes when this very service reserves loading time. Retain
    // the pending rider until its event; repeatedly comparing that reservation
    // to an unreserved competitor otherwise makes both trains wait forever.
    if let Some(pending) = stop.pending
        && pending.phase == ServicePhase::Boarding
        && journeys.can_reach(service, pending.destination)
        && let Some(index) = queue
            .passengers
            .iter()
            .position(|p| p.destination == pending.destination)
    {
        return Some(PendingService { index, ..pending });
    }
    if let Some(index) = queue.passengers.iter().position(|p| {
        let index = Shape::ALL
            .iter()
            .position(|shape| *shape == p.destination)
            .unwrap();
        stop.boarding[index] > 0 && journeys.can_reach(service, p.destination)
    }) {
        return Some(pending(
            ServicePhase::Boarding,
            index,
            queue.passengers[index].destination,
            false,
        ));
    }
    queue
        .passengers
        .iter()
        .position(|p| journeys.board(service, p.destination))
        .map(|index| {
            pending(
                ServicePhase::Boarding,
                index,
                queue.passengers[index].destination,
                false,
            )
        })
}

/// Count the operations the service policy will actually perform. Reservations
/// must remain in this estimate even after their added loading time changes ETA.
fn remaining_work(
    onboard: &Onboard,
    platform: (&StationQueue, Shape),
    stop: &PassengerStop,
    withdrawing: bool,
    planning: (crate::game::journeys::Service, bool),
    journeys: &mut crate::game::journeys::Journeys,
) -> usize {
    let (queue, shape) = platform;
    let (service, parallel) = planning;
    let deliveries = onboard
        .passengers
        .iter()
        .filter(|p| p.destination == shape)
        .count();
    let platform_deliveries = if withdrawing {
        0
    } else {
        queue
            .passengers
            .iter()
            .filter(|p| p.destination == shape)
            .count()
    };
    let transfers = onboard
        .passengers
        .iter()
        .filter(|p| {
            p.destination != shape && {
                if let Some(withdrawal) = &stop.withdrawal {
                    withdrawal.passengers.contains(p)
                } else {
                    withdrawing
                        || (!stop.first_pickup_recorded && !journeys.board(service, p.destination))
                }
            }
        })
        .count();
    let seats = onboard.capacity.saturating_sub(onboard.passengers.len()) + deliveries + transfers;
    let boarding = if withdrawing {
        0
    } else {
        queue
            .passengers
            .iter()
            .filter(|p| {
                if p.destination == shape {
                    return false;
                }
                let index = Shape::ALL
                    .iter()
                    .position(|shape| *shape == p.destination)
                    .unwrap();
                (stop.boarding[index] > 0 && journeys.can_reach(service, p.destination))
                    || journeys.board(service, p.destination)
            })
            .count()
            .min(seats)
    };
    if !parallel {
        return deliveries + platform_deliveries + transfers + boarding;
    }
    let units = onboard.unit_count().max(1);
    let mut offload = vec![0usize; units];
    let mut room = vec![TRAIN_CAPACITY; units];
    for (index, p) in onboard.passengers.iter().enumerate() {
        let unit = p.unit.unwrap_or(index / TRAIN_CAPACITY).min(units - 1);
        room[unit] = room[unit].saturating_sub(1);
        let leaving = p.destination == shape
            || if let Some(w) = &stop.withdrawal {
                w.passengers.contains(p)
            } else {
                withdrawing
                    || (!stop.first_pickup_recorded && !journeys.board(service, p.destination))
            };
        if leaving {
            offload[unit] += 1;
            room[unit] += 1;
        }
    }
    offload[0] += platform_deliveries;
    let unload_pulses = offload.into_iter().max().unwrap_or(0);
    let boarding_pulses = if boarding == 0 {
        0
    } else {
        (1..=TRAIN_CAPACITY)
            .find(|pulse| room.iter().map(|room| (*room).min(*pulse)).sum::<usize>() >= boarding)
            .unwrap_or(TRAIN_CAPACITY)
    };
    unload_pulses + boarding_pulses
}

type ServiceContext<'w> = (
    Res<'w, Time<Fixed>>,
    Res<'w, GameClock>,
    Res<'w, Network>,
    ResMut<'w, PassengerDemand>,
    Res<'w, crate::game::modes::ModeSelection>,
);
pub(super) fn service_trains(
    context: ServiceContext,
    facilities: Query<Entity, With<crate::game::interchanges::Interchange>>,
    mut stats: ResMut<PassengerStats>,
    mut trains: Vehicles,
    mut stations: Query<(Entity, &Station, &mut StationQueue)>,
    mut events: MessageWriter<PassengerServiceEvent>,
    mut cache: Local<crate::game::journeys::JourneyCache>,
) {
    let (time, clock, network, mut demand, mode) = context;
    let parallel = matches!(
        mode.active,
        crate::game::modes::GameMode::Endless | crate::game::modes::GameMode::Creative
    );
    if trains.is_empty() {
        return;
    }
    let dt = time.delta_secs();
    let mut ids = trains.iter().map(|(id, ..)| id).collect::<Vec<_>>();
    ids.sort_by_key(|id| id.to_bits());
    let map = stations
        .iter()
        .map(|(id, s, _)| (id, s.shape, s.position))
        .collect::<Vec<_>>();
    let positions = map
        .iter()
        .map(|(id, _, p)| (*id, *p))
        .collect::<HashMap<_, _>>();
    let frame = crate::game::traffic::TrafficFrame(
        trains
            .iter()
            .map(|(id, train, leg, _, _, stock, ..)| {
                crate::game::traffic::VehiclePosition::new(id, train, leg, stock)
            })
            .collect(),
    );
    let holds = crate::game::departure::holds_with_releases(
        &frame,
        &network,
        |id| positions.get(&id).copied(),
        |id| trains.get(id).map_or(0., |(_, t, ..)| t.dwell),
        |id| trains.get(id).map_or(0., |(_, _, _, _, m, ..)| m.speed),
        |id| {
            trains.get(id).map_or(
                crate::game::motion::VehicleKind::Locomotive.definition(),
                |(_, _, _, _, m, ..)| m.definition(),
            )
        },
        (
            |_| DEPARTURE_DELAY_SECONDS,
            |id| {
                let (_, t, leg, onboard, motion, _, stop, retiring, transfer) =
                    trains.get(id).ok()?;
                let leaves_line = match transfer {
                    Some(PendingTransfer::Locomotive(None)) => true,
                    Some(PendingTransfer::Locomotive(Some(target))) => target.line != t.line,
                    _ => false,
                };
                if retiring.is_none() && !leaves_line && network.lines[t.line].stops.len() >= 2 {
                    return None;
                }
                if motion.speed <= 0.001 && t.distance <= 0.001 {
                    let interval = PASSENGER_SERVICE_SECONDS
                        * if facilities.contains(leg.from) {
                            0.5
                        } else {
                            1.
                        };
                    let pulses = if parallel {
                        (0..onboard.unit_count())
                            .map(|unit| onboard.unit_passengers(unit).count())
                            .max()
                            .unwrap_or(0)
                    } else {
                        onboard.passengers.len()
                    };
                    if pulses == 0 {
                        return Some(0.);
                    }
                    let first = if matches!(
                        stop.phase,
                        ServicePhase::Idle | ServicePhase::Ready | ServicePhase::Departing
                    ) {
                        interval
                    } else {
                        stop.remaining.max(0.)
                    };
                    return Some(first + pulses.saturating_sub(1) as f32 * interval);
                }
                let interval =
                    PASSENGER_SERVICE_SECONDS * if facilities.contains(leg.to) { 0.5 } else { 1. };
                Some(
                    crate::game::motion::Profile::with_vehicle(
                        (leg.path.length() - t.distance).max(0.),
                        motion.speed,
                        true,
                        motion.definition(),
                    )
                    .duration()
                        + if parallel {
                            (0..onboard.unit_count())
                                .map(|unit| onboard.unit_passengers(unit).count())
                                .max()
                                .unwrap_or(0) as f32
                                * interval
                        } else {
                            onboard.passengers.len() as f32 * interval
                        },
                )
            },
        ),
    );
    let mut services = ids
        .iter()
        .filter_map(|id| {
            let (_, t, l, o, m, _, _, retiring, transfer) = trains.get(*id).ok()?;
            if retiring.is_some() || transfer.is_some() || network.lines[t.line].stops.len() < 2 {
                return None;
            }
            let mut service = crate::game::journeys::Service::new(*id, t, l, m, o);
            service.dwell = holds.get(id).copied().unwrap_or(t.dwell);
            Some(service)
        })
        .collect::<Vec<_>>();
    let interchanges = facilities.iter().collect();
    let queues = stations
        .iter()
        .map(|(id, _, queue)| {
            (
                id,
                Shape::ALL.map(|shape| {
                    queue
                        .passengers
                        .iter()
                        .filter(|p| p.destination == shape)
                        .count()
                }),
            )
        })
        .collect::<Vec<_>>();
    let journeys = cache.refresh_with_queues(&network, &map, &interchanges, &services, &queues);
    // Operations due in this tick are processed in phase order, then stable train
    // order. Transfers therefore reach the platform before any boarding decision.
    let mut due = Vec::new();
    for id in &ids {
        let Ok((_, mut train, leg, mut onboard, motion, stock, mut stop, retiring, transfer)) =
            trains.get_mut(*id)
        else {
            continue;
        };
        if motion.speed > 0.001 || (train.distance > 0.001 && train.distance < leg.path.length()) {
            if stop.station.is_some() {
                *stop = PassengerStop::default();
            }
            continue;
        }
        if onboard.passengers.iter().any(|p| p.unit.is_none()) {
            onboard.assign_units();
        }
        let station_id = if train.distance < 0.001 {
            leg.from
        } else {
            leg.to
        };
        let Ok((_, station, queue)) = stations.get(station_id) else {
            continue;
        };
        let withdrawing =
            retiring.is_some() || transfer.is_some() || network.lines[train.line].stops.len() < 2;
        if stop.station != Some(station_id) {
            *stop = PassengerStop {
                station: Some(station_id),
                ..Default::default()
            };
        }
        let interval = PASSENGER_SERVICE_SECONDS
            * if facilities.contains(station_id) {
                0.5
            } else {
                1.
            };
        if stop.interval > 0.
            && stop.interval != interval
            && matches!(
                stop.phase,
                ServicePhase::Unloading | ServicePhase::Transferring | ServicePhase::Boarding
            )
        {
            stop.remaining *= interval / stop.interval;
        }
        stop.interval = interval;
        let carriage = match transfer {
            Some(PendingTransfer::Carriage { index, .. }) => Some(*index),
            _ => None,
        };
        if withdrawing
            && stop
                .withdrawal
                .as_ref()
                .is_none_or(|w| w.carriage != carriage)
        {
            let passengers = onboard
                .passengers
                .iter()
                .enumerate()
                .filter(|(i, p)| carriage.is_none_or(|c| p.unit.unwrap_or(i / TRAIN_CAPACITY) == c))
                .map(|(_, p)| *p)
                .collect();
            stop.withdrawal = Some(Withdrawal {
                carriage,
                passengers,
            });
            // Preserve the next event's timer when withdrawal interrupts service.
            if matches!(
                stop.phase,
                ServicePhase::Idle | ServicePhase::Ready | ServicePhase::Departing
            ) {
                stop.remaining = interval;
            }
        } else if !withdrawing {
            stop.withdrawal = None;
        }
        let service = services
            .iter()
            .find(|s| s.entity == *id)
            .copied()
            .unwrap_or_else(|| {
                crate::game::journeys::Service::new(*id, &train, leg, motion, &onboard)
            });
        // A train can use its own next seat after completing its pending unload.
        let op = operation(
            &onboard,
            queue,
            station.shape,
            &stop,
            withdrawing,
            service,
            journeys,
        );
        if let Some(op) = op {
            if op.phase == ServicePhase::Boarding && stop.boarding.iter().all(|count| *count == 0) {
                let mut seats = onboard.capacity.saturating_sub(onboard.passengers.len());
                for p in &queue.passengers {
                    if seats == 0 {
                        break;
                    }
                    if p.destination == op.destination || journeys.board(service, p.destination) {
                        let index = Shape::ALL
                            .iter()
                            .position(|shape| *shape == p.destination)
                            .unwrap();
                        stop.boarding[index] += 1;
                        seats -= 1;
                    }
                }
            }
            if matches!(
                stop.phase,
                ServicePhase::Idle | ServicePhase::Ready | ServicePhase::Departing
            ) {
                stop.remaining = interval;
            }
            stop.phase = op.phase;
            stop.pending = Some(op);
            stop.remaining -= dt;
            if stop.remaining <= 0.00001 {
                let carry = stop.remaining.min(0.);
                if parallel {
                    for unit in 0..=stock.carriages {
                        due.push((*id, op.phase, Some(unit), carry));
                    }
                } else {
                    due.push((*id, op.phase, None, carry));
                }
            }
            let work = remaining_work(
                &onboard,
                (queue, station.shape),
                &stop,
                withdrawing,
                (service, parallel),
                journeys,
            );
            train.dwell = stop.remaining.max(0.)
                + work.saturating_sub(1) as f32 * interval
                + if withdrawing {
                    0.
                } else {
                    DEPARTURE_DELAY_SECONDS
                };
        } else {
            stop.pending = None;
            if withdrawing {
                stop.phase = ServicePhase::Ready;
                stop.remaining = 0.;
                train.dwell = DEPARTURE_DELAY_SECONDS;
                continue;
            }
            if !matches!(stop.phase, ServicePhase::Departing | ServicePhase::Ready) {
                stop.phase = ServicePhase::Departing;
                stop.remaining = DEPARTURE_DELAY_SECONDS;
            }
            if stop.phase == ServicePhase::Departing {
                stop.remaining = (stop.remaining - dt).max(0.);
                if stop.remaining <= 0.00001 {
                    stop.phase = ServicePhase::Ready;
                }
            }
            train.dwell = stop.remaining;
        }
    }
    due.sort_by_key(|(id, phase, unit, _)| {
        (
            match phase {
                ServicePhase::Unloading => 0,
                ServicePhase::Transferring => 1,
                _ => 2,
            },
            id.to_bits(),
            unit.unwrap_or(0),
        )
    });
    for (id, expected_phase, unit, carry) in due {
        let Ok((_, mut train, leg, mut onboard, motion, _, mut stop, retiring, transfer)) =
            trains.get_mut(id)
        else {
            continue;
        };
        let Some(station_id) = stop.station else {
            continue;
        };
        let Ok((_, station, mut queue)) = stations.get_mut(station_id) else {
            continue;
        };
        let withdrawing =
            retiring.is_some() || transfer.is_some() || network.lines[train.line].stops.len() < 2;
        let service = services
            .iter()
            .find(|s| s.entity == id)
            .copied()
            .unwrap_or_else(|| {
                crate::game::journeys::Service::new(id, &train, leg, motion, &onboard)
            });
        // Another train may have consumed the pending platform passenger. Resolve
        // again against the live queue without removing or duplicating a reservation.
        let op = operation_for_unit(
            &onboard,
            &queue,
            station.shape,
            &stop,
            withdrawing,
            (service, unit),
            journeys,
        );
        let Some(op) = op else {
            if unit.is_some() {
                continue;
            }
            stop.phase = ServicePhase::Departing;
            stop.pending = None;
            stop.remaining = DEPARTURE_DELAY_SECONDS;
            train.dwell = stop.remaining;
            continue;
        };
        if unit.is_some()
            && (op.phase == ServicePhase::Boarding) != (expected_phase == ServicePhase::Boarding)
        {
            continue;
        }
        let (passenger, kind) = match op.phase {
            ServicePhase::Unloading if op.platform_delivery => {
                let p = queue
                    .passengers
                    .remove(op.index)
                    .unwrap()
                    .settle_waiting(queue.wait_clock);
                stats.record_delivery(p);
                (p, PassengerEventKind::Delivered)
            }
            ServicePhase::Unloading => {
                let p = onboard.passengers.remove(op.index);
                stats.record_delivery(p);
                (p, PassengerEventKind::Delivered)
            }
            ServicePhase::Transferring => {
                let mut p = onboard.passengers.remove(op.index);
                p.waiting_since = Some(queue.wait_clock);
                queue.passengers.push_back(p);
                (p, PassengerEventKind::Transferred)
            }
            ServicePhase::Boarding => {
                let mut p = queue
                    .passengers
                    .remove(op.index)
                    .unwrap()
                    .settle_waiting(queue.wait_clock);
                if p.last_train.is_some_and(|previous| previous != id) {
                    p.transfers = p.transfers.saturating_add(1);
                }
                p.last_train = Some(id);
                p.unit = Some(unit.unwrap_or_else(|| {
                    (0..onboard.unit_count())
                        .find(|unit| onboard.unit_passengers(*unit).count() < TRAIN_CAPACITY)
                        .unwrap()
                }));
                onboard.passengers.push(p);
                let index = Shape::ALL
                    .iter()
                    .position(|shape| *shape == p.destination)
                    .unwrap();
                stop.boarding[index] = stop.boarding[index].saturating_sub(1);
                if !stop.first_pickup_recorded {
                    demand.record_first_pickup(station_id);
                    stop.first_pickup_recorded = true;
                }
                (p, PassengerEventKind::Boarded)
            }
            _ => continue,
        };
        // A queue clock is attached at the transfer event; compare the original
        // onboard identity so identical destinations with different trip histories
        // cannot consume another carriage passenger's withdrawal reservation.
        let mut identity = passenger;
        identity.waiting_since = None;
        if let Some(w) = &mut stop.withdrawal
            && let Some(index) = w.passengers.iter().position(|p| *p == identity)
        {
            w.passengers.remove(index);
        }
        events.write(PassengerServiceEvent {
            train: id,
            line: train.line,
            station: station_id,
            passenger,
            kind,
            at: clock.elapsed + f64::from(dt + carry),
        });
        stop.phase = op.phase;
        stop.pending = None;
        stop.remaining = (stop.interval + carry).max(0.);
        // Release forecasts see the newly occupied/freed seat in the same tick.
        if let Some(s) = services.iter_mut().find(|s| s.entity == id) {
            s.full = onboard.passengers.len() >= onboard.capacity;
            s.load = Shape::ALL.map(|shape| {
                onboard
                    .passengers
                    .iter()
                    .filter(|p| p.destination == shape)
                    .count()
            });
            s.capacity = onboard.capacity;
            s.unload_destinations =
                Shape::ALL.map(|shape| onboard.passengers.iter().any(|p| p.destination == shape));
            journeys.refresh_services(&services);
        }
        let current = services
            .iter()
            .find(|s| s.entity == id)
            .copied()
            .unwrap_or(service);
        stop.pending = operation(
            &onboard,
            &queue,
            station.shape,
            &stop,
            withdrawing,
            current,
            journeys,
        );
        if let Some(pending) = stop.pending {
            stop.phase = pending.phase;
            let work = remaining_work(
                &onboard,
                (&queue, station.shape),
                &stop,
                withdrawing,
                (current, parallel),
                journeys,
            );
            train.dwell = stop.remaining
                + work.saturating_sub(1) as f32 * stop.interval
                + if withdrawing {
                    0.
                } else {
                    DEPARTURE_DELAY_SECONDS
                };
        } else if withdrawing {
            stop.phase = ServicePhase::Ready;
            stop.remaining = 0.;
            train.dwell = 0.;
        } else {
            stop.phase = ServicePhase::Departing;
            stop.remaining = (DEPARTURE_DELAY_SECONDS + carry).max(0.);
            train.dwell = stop.remaining;
        }
    }
}

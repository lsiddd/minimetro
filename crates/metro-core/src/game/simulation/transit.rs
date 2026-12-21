//! Consecutive fixed ticks between discrete events. The host always runs a
//! normal fixed tick on either side, including the tick of the next event.
use super::{stops::StopPlan, *};
use crate::game::{
    maps::{CityMap, MapSelection},
    modes::{GameMode, ModeSelection},
    passengers::{PassengerDemand, PassengerStats, PassengerStop, ServicePhase, StationQueue},
    progression::{WEEK_SECONDS, WeeklyProgress},
    state::{DAY_SECONDS, GameClock, GameState, OVERCROWDING_DEFEAT_SECONDS, Overcrowding},
    stations::{CityGenerator, Shape},
    transfers::PendingTransfer,
};
use bevy::ecs::system::BoxedSystem;

pub struct Transit(BoxedSystem<In<(u32, Option<f32>)>, u32>);

impl Transit {
    pub fn new(world: &mut World) -> Self {
        let mut system = IntoSystem::into_system(advance);
        system.initialize(world);
        Self(Box::new(system))
    }

    /// Only used between complete headless ticks with no per-tick observers.
    pub fn run(&mut self, world: &mut World, limit: u32, critical: Option<f32>) -> u32 {
        self.0
            .run((limit, critical), world)
            .expect("initialized transit system")
    }
}

#[derive(Default)]
struct Scratch {
    stops: Vec<(StopPlan, usize)>,
    pending: Vec<(bool, Option<LegAdvance>, usize)>,
}

/// Only count work that cannot change with the other trains' ETAs. The
/// pulse itself (including another train consuming a reservation) runs in
/// the full schedule.
fn fixed_work(
    stop: &PassengerStop,
    onboard: &Onboard,
    queue: &StationQueue,
    shape: Shape,
    next: impl FnOnce() -> Option<Shape>,
    mut served: impl FnMut(Shape) -> bool,
) -> Option<usize> {
    let riders = &onboard.passengers;
    if stop.phase == ServicePhase::Unloading
        && queue
            .passengers
            .iter()
            .all(|p| p.destination != shape && !served(p.destination))
    {
        let op = stop.pending?;
        let mut deliveries = riders
            .iter()
            .enumerate()
            .filter(|(_, p)| p.destination == shape);
        if op.phase != ServicePhase::Unloading
            || op.platform_delivery
            || op.destination != shape
            || op.index != deliveries.next()?.0
        {
            return None;
        }
        let work = 1 + deliveries.count();
        return (stop.first_pickup_recorded || work == riders.len()).then_some(work);
    }
    if (!riders.is_empty() && !stop.first_pickup_recorded)
        || riders
            .iter()
            .chain(&queue.passengers)
            .any(|p| p.destination == shape)
    {
        return None;
    }
    let seats = onboard.capacity.saturating_sub(riders.len());
    if stop.phase == ServicePhase::Departing
        && stop.pending.is_none()
        && (seats == 0 || queue.passengers.iter().all(|p| !served(p.destination)))
    {
        return Some(0);
    }
    // A reservation to the very next stop needs no onward connection.
    // Other destinations cannot affect dwell once the direct riders fill it.
    let op = stop.pending?;
    if seats == 0
        || stop.phase != ServicePhase::Boarding
        // Active boarding freezes an overcrowded platform's pressure clock.
        || queue.overcrowded()
        || op.phase != stop.phase
        || stop.boarding[op.destination as usize] == 0
        || next()? != op.destination
    {
        return None;
    }
    let mut direct = queue
        .passengers
        .iter()
        .enumerate()
        .filter(|(_, p)| p.destination == op.destination);
    if direct.next()?.0 != op.index {
        return None;
    }
    let work = 1 + direct.take(seats - 1).count();
    (work == seats
        || queue
            .passengers
            .iter()
            .all(|p| p.destination == op.destination || !served(p.destination)))
    .then_some(work)
}

type Context<'w> = (
    Res<'w, Time<Fixed>>,
    Res<'w, State<GameState>>,
    Res<'w, ModeSelection>,
    Res<'w, MapSelection>,
    Res<'w, Network>,
    Res<'w, Fleet>,
    ResMut<'w, VehicleTraffic>,
);
type Clocks<'w> = (
    ResMut<'w, GameClock>,
    ResMut<'w, WeeklyProgress>,
    ResMut<'w, CityGenerator>,
    ResMut<'w, PassengerDemand>,
    ResMut<'w, PassengerStats>,
);
type Withdrawals<'w, 's> = Query<'w, 's, (), Or<(With<PendingTransfer>, With<RetiringTrain>)>>;

fn advance(
    In((limit, critical)): In<(u32, Option<f32>)>,
    (time, state, mode, maps, network, fleet, mut traffic): Context,
    (mut clock, mut weekly, mut city, mut demand, mut stats): Clocks,
    mut trains: MovingVehicles<'_, '_, &'static mut PassengerStop>,
    withdrawals: Withdrawals,
    mut stations: Query<(&Station, &mut StationQueue, &mut Overcrowding)>,
    mut scratch: Local<Scratch>,
) -> u32 {
    if *state.get() != GameState::Playing
        || mode.active != GameMode::Normal
        || maps.active != CityMap::London
        || !demand.enabled
        || weekly.offers.is_some()
    {
        return 0;
    }
    // Keep the full tick's directed length cache, including its original
    // accumulation order for routes first encountered in reverse.
    let VehicleTraffic {
        lengths,
        frame: traffic,
    } = &mut *traffic;
    let Scratch { stops, pending } = &mut *scratch;
    stops.clear();
    traffic.0.clear();
    let mut boarding = false;
    let mut served_shapes = None;
    for (entity, train, leg, _, _, stock, riders, motion, stop) in &trains {
        if motion.shinkansen.is_none() {
            return 0;
        }
        let withdrawing = withdrawals.contains(entity) || train.route(&network).is_none();
        let mut work = 0;
        if stop.station.is_some() && withdrawing {
            // A whole locomotive unloads one rider per pulse, irrespective
            // of any future journey or waiting passengers at this station.
            if motion.speed != 0.
                || motion.placement_departure_pending
                || train.dwell < stop.remaining
                || !((stop.station == Some(leg.from) && train.distance == 0.)
                    || (stop.station == Some(leg.to) && train.distance == leg.path.length()))
                || !matches!(
                    stop.phase,
                    ServicePhase::Unloading | ServicePhase::Transferring
                )
                || stop.pending.is_none()
                || riders.passengers.is_empty()
                || !stop
                    .withdrawal
                    .as_ref()
                    .is_some_and(|w| w.carriage.is_none() && w.passengers == riders.passengers)
            {
                return 0;
            }
            work = riders.passengers.len();
        } else if stop.station.is_some() {
            let Ok((station, queue, _)) = stations.get(leg.from) else {
                return 0;
            };
            if stop.station != Some(leg.from)
                || motion.placement_departure_pending
                || train.distance != 0.
                || motion.speed != 0.
                || stop.withdrawal.is_some()
            {
                return 0;
            }
            let Some(count) = fixed_work(
                stop,
                riders,
                queue,
                station.shape,
                || {
                    if !train.serves_leg(&network, leg)
                        || !train.dwell.is_finite()
                        || !leg.path.length().is_finite()
                        || leg.path.length() <= 0.
                    {
                        return None;
                    }
                    stations.get(leg.to).ok().map(|(s, _, _)| s.shape)
                },
                |shape| {
                    // No timetable can deliver to a shape outside every line. New
                    // stations and changes to the network run on a full tick.
                    let served = served_shapes.get_or_insert_with(|| {
                        let mut shapes = [false; 10];
                        for line in &network.lines {
                            for &id in &line.stops {
                                if let Ok((station, _, _)) = stations.get(id) {
                                    shapes[station.shape as usize] = true;
                                }
                            }
                        }
                        shapes
                    });
                    served[shape as usize]
                },
            ) else {
                return 0;
            };
            work = count;
            boarding |= stop.phase == ServicePhase::Boarding;
        } else if !motion.placement_departure_pending
            && (train.dwell != 0. || train.distance <= 0.001 || train.distance >= leg.path.length())
        {
            return 0;
        }
        traffic
            .0
            .push(VehiclePosition::new(entity, train, leg, stock));
        let plan = StopPlan::for_leg(&network, train, leg, riders, withdrawing, || {
            stations
                .get(leg.to)
                .ok()
                .map(|(s, queue, _)| (s.shape, !queue.passengers.is_empty()))
        });
        stops.push((plan, work));
    }
    let shared_lane = traffic.shares_lane();
    if boarding && shared_lane {
        return 0;
    }
    // A train retirement can free stock for automatic deployment next tick.
    if stops.len() < fleet.locomotives
        && network
            .lines
            .iter()
            .enumerate()
            .take(network.unlocked)
            .any(|(i, l)| {
                l.stops.len() >= 2 && fleet.serviced.get(&i) != Some(&network.generations[i])
            })
    {
        return 0;
    }
    let dt = time.delta_secs();
    let seconds = time.delta_secs_f64();
    let next_birth = demand.next_london_event();
    let mut peak = 0.0_f32;
    let mut rising = f32::NEG_INFINITY;
    let mut falling = f32::INFINITY;
    // The queue cannot change in transit. An existing alarm only needs
    // another full tick when it clears, so the event window can re-arm it.
    for (_, queue, pressure) in &stations {
        peak = peak.max(pressure.seconds);
        if let Some(threshold) = critical {
            if pressure.fraction() < threshold {
                if queue.overcrowded() {
                    rising = rising.max(pressure.seconds);
                }
            } else if !queue.overcrowded() {
                falling = falling.min(pressure.seconds);
            }
        }
    }
    let day = (clock.elapsed / DAY_SECONDS).floor();
    let mut elapsed = 0;
    'ticks: while elapsed < limit {
        let now = clock.elapsed + seconds;
        // Publish the last sample of the day in the full schedule.
        if ((now + seconds) / DAY_SECONDS).floor() != day
            || now >= f64::from(weekly.week) * WEEK_SECONDS
            || demand.elapsed + seconds + 1e-9 >= next_birth
            // Defeat skips the efficiency system, so its preceding tick must run.
            || (peak + dt) + dt >= OVERCROWDING_DEFEAT_SECONDS
            || critical.is_some_and(|threshold| {
                Overcrowding { seconds: rising + dt }.fraction() >= threshold
                    || Overcrowding { seconds: falling - dt }.fraction() < threshold
            })
        {
            break;
        }
        pending.clear();
        for (((_, train, leg, _, _, _, _, motion, service), &(plan, work)), follower) in
            trains.iter().zip(stops.iter()).zip(&traffic.0)
        {
            let Some(stop) = plan.local(motion, leg.path.length() - train.distance, dt) else {
                break 'ticks;
            };
            let allowance = if shared_lane {
                traffic.allowance(
                    follower,
                    &network,
                    lengths,
                    |id| stations.get(id).ok().map(|(s, _, _)| s.position),
                    motion.definition().braking_distance(motion.speed) + motion.max_speed() * dt,
                )
            } else {
                f32::INFINITY
            };
            if motion.placement_departure_pending {
                if train.dwell + 1e-6 < dt {
                    break 'ticks;
                }
                pending.push((stop, None, work));
                continue;
            }
            if service.station.is_some() {
                if service.remaining - dt <= 0.00001 {
                    break 'ticks;
                }
                pending.push((stop, None, work));
                continue;
            }
            let advance = advance_leg(
                train,
                leg,
                &TrainMotion {
                    stop_at_next: stop,
                    ..*motion
                },
                allowance,
                dt,
            );
            // A blocked train can exhaust its clearance without leaving the leg.
            // Even on a retired rail, only crossing its endpoint needs a full tick.
            if (advance.reached_boundary && !advance.blocked)
                || train.distance + advance.distance >= leg.path.length()
            {
                break 'ticks;
            }
            pending.push((stop, Some(advance), work));
        }
        if !city.growth.advance_before_event(seconds) {
            break;
        }
        // No birth, junction, station service, transfer or topology change can
        // occur. Preserve the same per-tick floating point operations and order.
        for ((vehicle, (stop, step, work)), follower) in
            trains.iter_mut().zip(pending.drain(..)).zip(&mut traffic.0)
        {
            let (
                _,
                mut train,
                leg,
                mut transform,
                mut trail,
                stock,
                mut riders,
                mut motion,
                mut service,
            ) = vehicle;
            motion.stop_at_next = stop;
            let Some(step) = step else {
                if motion.placement_departure_pending {
                    train.dwell = (train.dwell - dt).max(0.);
                } else {
                    service.remaining -= dt;
                    train.dwell = service.remaining;
                    if work != 0 {
                        train.dwell += (work - 1) as f32 * service.interval;
                        if service.withdrawal.is_none() {
                            train.dwell += STATION_DWELL;
                        }
                    }
                }
                continue;
            };
            motion.speed = step.speed;
            train.distance += step.distance;
            follower.distance = train.distance;
            record_travel(
                step.distance,
                &train,
                &leg,
                (&mut transform, &mut trail, stock),
                riders.bypass_change_detection(),
                Some(&mut stats),
            );
        }
        clock.elapsed = now;
        weekly.grace_remaining = (weekly.grace_remaining - dt).max(0.);
        demand.elapsed += seconds;
        peak += dt;
        rising += dt;
        falling -= dt;
        elapsed += 1;
    }
    if elapsed != 0 {
        for (_, mut queue, mut pressure) in &mut stations {
            let queue = queue.bypass_change_detection();
            queue.begin_waiting();
            let delta = if queue.overcrowded() { dt } else { -dt };
            for _ in 0..elapsed {
                queue.wait_clock += seconds;
                pressure.seconds = (pressure.seconds + delta).max(0.);
            }
        }
    }
    elapsed
}

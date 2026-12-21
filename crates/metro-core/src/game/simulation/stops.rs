//! Decide service before moving, from one immutable passenger/vehicle snapshot.
use super::*;
use crate::game::{
    interchanges::{INTERCHANGE_DWELL, Interchange},
    journeys::{JourneyCache, Service},
    passengers::StationQueue,
    transfers::PendingTransfer,
};
use std::collections::{HashMap, HashSet};

type Vehicles<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static Train,
        &'static RailLeg,
        &'static Onboard,
        &'static mut TrainMotion,
        Option<&'static RetiringTrain>,
        Option<&'static PendingTransfer>,
    ),
>;

#[derive(Clone, Copy)]
pub(super) enum StopPlan {
    Stop,
    Pass,
    Forecast(Entity, i8),
}

impl StopPlan {
    pub(super) fn for_leg(
        network: &Network,
        train: &Train,
        leg: &RailLeg,
        onboard: &Onboard,
        withdrawing: bool,
        platform: impl FnOnce() -> Option<(crate::game::stations::Shape, bool)>,
    ) -> Self {
        let mut direction = train.direction;
        let Some(next) = train
            .route(network)
            .and_then(|line| next_stop(line, leg.to, &mut direction))
        else {
            return Self::Stop;
        };
        if direction != train.direction || withdrawing {
            return Self::Stop;
        }
        let Some((shape, waiting)) = platform() else {
            return Self::Stop;
        };
        if waiting || onboard.passengers.iter().any(|p| p.destination == shape) {
            Self::Stop
        } else if onboard.passengers.is_empty() {
            Self::Pass
        } else {
            Self::Forecast(next, direction)
        }
    }

    pub(super) fn local(self, motion: &TrainMotion, remaining: f32, dt: f32) -> Option<bool> {
        let step = motion.max_speed() * dt;
        if motion.stop_at_next
            && remaining <= motion.definition().braking_distance(motion.speed) + step + 0.001
        {
            return Some(true);
        }
        match self {
            Self::Stop => Some(true),
            Self::Pass => Some(false),
            // Do not solve transfers until braking from maximum speed becomes relevant.
            Self::Forecast(..)
                if remaining > motion.definition().braking_distance(motion.max_speed()) + step =>
            {
                Some(false)
            }
            Self::Forecast(..) => None,
        }
    }
}

pub(super) fn plan_stops(
    network: Res<Network>,
    time: Res<Time<Fixed>>,
    stations: Query<(Entity, &Station, &StationQueue)>,
    facilities: Query<Entity, With<Interchange>>,
    mut vehicles: Vehicles,
    mut cache: Local<JourneyCache>,
) {
    // Most ticks need only local stop rules. Defer the immutable city/fleet
    // snapshot until at least one approaching train needs a journey decision.
    let mut candidates = Vec::new();
    for (id, train, leg, onboard, mut motion, retiring, transfer) in &mut vehicles {
        let plan = StopPlan::for_leg(
            &network,
            train,
            leg,
            onboard,
            retiring.is_some() || transfer.is_some(),
            || {
                stations
                    .get(leg.to)
                    .ok()
                    .map(|(_, station, queue)| (station.shape, !queue.passengers.is_empty()))
            },
        );
        let remaining = (leg.path.length() - train.distance).max(0.);
        if let Some(stop) = plan.local(&motion, remaining, time.delta_secs()) {
            motion.stop_at_next = stop;
        } else if let StopPlan::Forecast(next, direction) = plan {
            candidates.push((id, next, direction));
        }
    }
    if candidates.is_empty() {
        return;
    }
    let map = stations
        .iter()
        .map(|(id, station, _)| (id, station.shape, station.position))
        .collect::<Vec<_>>();
    let facilities = facilities.iter().collect::<HashSet<_>>();
    let services = vehicles
        .iter()
        .filter(|(_, train, _, _, _, retiring, transfer)| {
            train.route(&network).is_some() && retiring.is_none() && transfer.is_none()
        })
        .map(|(id, train, leg, onboard, motion, _, _)| {
            Service::new(&network, id, train, leg, motion, onboard)
        })
        .collect::<Vec<_>>();
    let layout = crate::game::tracks::TrackLayout::new(&network, |id| {
        stations
            .get(id)
            .ok()
            .map(|(_, station, _)| station.position)
    });
    let queues = stations
        .iter()
        .map(|(id, _, queue)| (id, queue.passengers.len()))
        .collect::<Vec<_>>();
    let journeys = cache.refresh_with_queues(&network, &map, &facilities, &services, &queues);
    for (id, next, direction) in candidates {
        let (_, train, leg, onboard, mut motion, _, _) = vehicles.get_mut(id).unwrap();
        let (_, station, queue) = stations.get(leg.to).unwrap();
        let Some(length) = layout.length_for(train.line, leg.to, next) else {
            motion.stop_at_next = true;
            continue;
        };
        let current = Service::new(&network, id, train, leg, &motion, onboard);
        let arrival = current.arrival();
        let future = Service {
            active_link: true,
            from: leg.to,
            to: next,
            distance: 0.,
            direction,
            dwell: arrival
                + if facilities.contains(&leg.to) {
                    INTERCHANGE_DWELL
                } else {
                    STATION_DWELL
                },
            length,
            speed: 0.,
            ..current
        };
        // Many passengers share a destination; solve each choice only once.
        let mut decisions = HashMap::new();
        let mut boards = |destination| {
            *decisions
                .entry(destination)
                .or_insert_with(|| journeys.would_board(future, arrival, destination))
        };
        let transferring = onboard.passengers.iter().any(|p| !boards(p.destination));
        let boarding = onboard.passengers.len() < onboard.capacity
            && queue
                .passengers
                .iter()
                .any(|p| p.destination == station.shape || boards(p.destination));
        motion.stop_at_next = transferring || boarding;
    }
}

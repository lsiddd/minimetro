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
        let mut direction = train.direction;
        let next = next_stop(&network.lines[train.line], leg.to, &mut direction);
        let remaining = (leg.path.length() - train.distance).max(0.);
        let committed = motion.stop_at_next
            && remaining
                <= motion.definition().braking_distance(motion.speed)
                    + motion.max_speed() * time.delta_secs()
                    + 0.001;
        if next.is_none()
            || direction != train.direction
            || retiring.is_some()
            || transfer.is_some()
            || committed
        {
            motion.stop_at_next = true;
            continue;
        }
        let Ok((_, station, queue)) = stations.get(leg.to) else {
            motion.stop_at_next = true;
            continue;
        };
        let delivering = onboard
            .passengers
            .iter()
            .any(|p| p.destination == station.shape);
        if delivering || !queue.passengers.is_empty() {
            motion.stop_at_next = true;
            continue;
        }
        if onboard.passengers.is_empty() && queue.passengers.is_empty() {
            motion.stop_at_next = false;
            continue;
        }
        // Do not solve future transfers while the train is still far away.
        // At this distance there is time to brake even from maximum speed.
        if remaining
            > motion.definition().braking_distance(motion.max_speed())
                + motion.max_speed() * time.delta_secs()
        {
            motion.stop_at_next = false;
            continue;
        }
        candidates.push((id, next.unwrap(), direction));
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
        .filter(|(_, _, _, _, _, retiring, transfer)| retiring.is_none() && transfer.is_none())
        .map(|(id, train, leg, onboard, motion, _, _)| {
            Service::new(id, train, leg, motion, onboard)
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
        .map(|(id, _, queue)| {
            (
                id,
                crate::game::stations::Shape::ALL.map(|shape| {
                    queue
                        .passengers
                        .iter()
                        .filter(|p| p.destination == shape)
                        .count()
                }),
            )
        })
        .collect::<Vec<_>>();
    let journeys = cache.refresh_with_queues(&network, &map, &facilities, &services, &queues);
    for (id, next, direction) in candidates {
        let (_, train, leg, onboard, mut motion, _, _) = vehicles.get_mut(id).unwrap();
        let (_, station, queue) = stations.get(leg.to).unwrap();
        let Some(length) = layout.length_for(train.line, leg.to, next) else {
            motion.stop_at_next = true;
            continue;
        };
        let current = Service::new(id, train, leg, &motion, onboard);
        let arrival = current.arrival();
        let future = Service {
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

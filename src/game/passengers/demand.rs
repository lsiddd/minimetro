//! Stable origin/destination flows, separate from the evolving demand phases.
use super::{Passenger, PassengerDemand, PassengerStats, StationQueue, demand_profile};
use crate::game::{
    creative::StationDemand, maps::MapSelection, stations::Shape, stations::Station,
};
use bevy::prelude::*;

struct Flow {
    origin: Entity,
    destination: Shape,
    weight: usize,
}

#[derive(Resource, Default)]
pub(super) struct DemandTopology {
    flows: Vec<Flow>,
}

type DemandStations<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        Ref<'static, Station>,
        Option<Ref<'static, StationDemand>>,
    ),
    With<StationQueue>,
>;
type TopologyChanges<'w, 's> = (
    RemovedComponents<'w, 's, Station>,
    RemovedComponents<'w, 's, StationDemand>,
    RemovedComponents<'w, 's, StationQueue>,
    Query<'w, 's, (), Added<StationQueue>>,
);

/// Observe structural edits even while the simulation or demand is suspended.
/// Removal notifications must be consumed before Bevy expires them.
pub(super) fn refresh_topology(
    mut demand: ResMut<PassengerDemand>,
    stations: DemandStations,
    invalidation: TopologyChanges,
    mut topology: ResMut<DemandTopology>,
) {
    let (mut removed_stations, mut removed_settings, mut removed_queues, added_queues) =
        invalidation;
    let mut dirty = removed_stations.read().count() > 0;
    dirty |= removed_settings.read().count() > 0;
    dirty |= removed_queues.read().count() > 0;
    dirty |= !added_queues.is_empty();
    dirty |= stations.iter().any(|(_, station, setting)| {
        station.is_changed() || setting.is_some_and(|setting| setting.is_changed())
    });
    if dirty {
        let mut map = stations
            .iter()
            .map(|(entity, station, setting)| {
                (
                    entity,
                    station.shape,
                    setting.as_deref().copied().unwrap_or_default().weight(),
                )
            })
            .collect::<Vec<_>>();
        // Preserve RNG consumption and FIFO birth order across ECS allocation orders.
        map.sort_by_key(|(entity, _, _)| entity.to_bits());
        let available =
            Shape::ALL.map(|destination| map.iter().any(|(_, shape, _)| *shape == destination));
        topology.flows.clear();
        for (origin, shape, weight) in map {
            if weight == 0 {
                continue;
            }
            for (index, destination) in Shape::ALL.into_iter().enumerate() {
                if available[index] && demand_profile::allows(shape, destination) {
                    topology.flows.push(Flow {
                        origin,
                        destination,
                        weight,
                    });
                }
            }
        }
        demand
            .clocks
            .retain(|(entity, _), _| stations.contains(*entity));
    }
}

pub(super) fn spawn_passengers(
    time: Res<Time<Fixed>>,
    mut demand: ResMut<PassengerDemand>,
    mut stats: ResMut<PassengerStats>,
    maps: Option<Res<MapSelection>>,
    mut stations: Query<&mut StationQueue, With<Station>>,
    topology: Res<DemandTopology>,
) {
    if !demand.enabled {
        return;
    }
    demand.elapsed += time.delta_secs();
    let passenger_scale = maps
        .as_ref()
        .map_or(crate::game::maps::CityMap::Procedural, |maps| maps.active)
        .rules()
        .passenger_scale;
    let interval = (16.2 - demand.elapsed / 25.).max(3.9) / passenger_scale;
    let delta = time.delta_secs();
    let PassengerDemand { random, clocks, .. } = &mut *demand;
    for flow in &topology.flows {
        let phase = clocks
            .entry((flow.origin, flow.destination))
            .or_insert_with(|| random.unit() * 0.5);
        *phase += delta * flow.weight as f32 / interval;
        let births = phase.floor() as usize;
        *phase -= births as f32;
        if births > 0
            && let Ok(mut queue) = stations.get_mut(flow.origin)
        {
            queue.passengers.extend(std::iter::repeat_n(
                Passenger::new(flow.destination),
                births,
            ));
            stats.generated += births as u64;
        }
    }
}

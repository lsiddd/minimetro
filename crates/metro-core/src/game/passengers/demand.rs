//! Stable origin/destination flows, separate from the evolving demand phases.
use super::{
    Passenger, PassengerDemand, PassengerStats, StationQueue, TopologyInvalidation, demand_profile,
};
use crate::game::{
    creative::StationDemand,
    maps::MapSelection,
    modes::{GameMode, ModeSelection},
    stations::Shape,
    stations::Station,
};
use bevy::prelude::*;

struct Flow {
    origin: Entity,
    destination: Shape,
    weight: usize,
}

struct Origin {
    station: Entity,
    shape: Shape,
    weight: usize,
}

#[derive(Resource, Default)]
pub(super) struct DemandTopology {
    flows: Vec<Flow>,
    origins: Vec<Origin>,
    available: [bool; 10],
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
/// Observe structural edits even while the simulation or demand is suspended.
/// Removals remain pending until this system can refresh the snapshot.
pub(super) fn refresh_topology(
    mut demand: ResMut<PassengerDemand>,
    stations: DemandStations,
    mut invalidation: ResMut<TopologyInvalidation>,
    added_queues: Query<(), Added<StationQueue>>,
    mut topology: ResMut<DemandTopology>,
) {
    let mut dirty = std::mem::take(&mut invalidation.demand);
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
        topology.origins.clear();
        topology.available = available;
        for (origin, shape, weight) in map {
            topology.origins.push(Origin {
                station: origin,
                shape,
                weight,
            });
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
    mode: Res<ModeSelection>,
    mut stations: Query<&mut StationQueue, With<Station>>,
    topology: Res<DemandTopology>,
) {
    if !demand.enabled {
        return;
    }
    demand.elapsed += time.delta_secs_f64();
    let city = maps
        .as_ref()
        .map_or(crate::game::maps::CityMap::Procedural, |maps| maps.active);
    let passenger_scale = city.rules().passenger_scale;
    if city == crate::game::maps::CityMap::London {
        let PassengerDemand {
            random,
            elapsed,
            calendar,
            ..
        } = &mut *demand;
        for (station, destination) in
            calendar.advance(*elapsed, random, &topology, passenger_scale, mode.active)
        {
            if let Ok(mut queue) = stations.get_mut(station) {
                queue.passengers.push_back(Passenger::new(destination));
                stats.generated += 1;
            }
        }
        return;
    }
    let interval = (16.2 - demand.elapsed / 25.).max(3.9) as f32 / passenger_scale;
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

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct ScheduledBirth {
    at: f64,
    destination: Shape,
}
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct StationAgenda {
    #[serde(with = "crate::game::serialization::entity")]
    station: Entity,
    origin: Shape,
    day: u32,
    service: f32,
    pending: Vec<ScheduledBirth>,
}
/// The latent daily calendar and fractional draws travel with the save. Vec order
/// is retained across entity remapping so a restore consumes RNG in the same order.
#[derive(Debug, Default, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct DemandCalendar {
    agendas: Vec<StationAgenda>,
}
impl DemandCalendar {
    pub(crate) fn save_valid(&self) -> bool {
        let mut ids = std::collections::HashSet::new();
        self.agendas.len() <= 100_000
            && self.agendas.iter().all(|agenda| {
                ids.insert(agenda.station)
                    && (0.3..=5.).contains(&agenda.service)
                    && agenda.pending.len() <= 100_000
                    && agenda
                        .pending
                        .iter()
                        .all(|birth| birth.at.is_finite() && birth.at >= 0.)
                    && agenda.pending.windows(2).all(|p| p[0].at <= p[1].at)
            })
    }
    fn advance(
        &mut self,
        elapsed: f64,
        random: &mut crate::game::random::Random,
        topology: &DemandTopology,
        passenger_scale: f32,
        mode: GameMode,
    ) -> Vec<(Entity, Shape)> {
        use crate::game::state::DAY_SECONDS;
        let day = (elapsed / DAY_SECONDS).floor() as u32;
        // Between births, days and station edits there is no work. Restores may
        // reorder entity IDs, so compare against the sorted origins by ID too.
        if self.agendas.len() == topology.origins.len()
            && self
                .agendas
                .iter()
                .zip(&topology.origins)
                .all(|(agenda, origin)| {
                    if agenda.day < day
                        || agenda
                            .pending
                            .first()
                            .is_some_and(|birth| birth.at <= elapsed + 1e-9)
                    {
                        return false;
                    }
                    if agenda.station == origin.station {
                        return agenda.origin == origin.shape;
                    }
                    topology
                        .origins
                        .binary_search_by_key(&agenda.station.to_bits(), |o| o.station.to_bits())
                        .is_ok_and(|i| topology.origins[i].shape == agenda.origin)
                })
        {
            return Vec::new();
        }
        self.agendas.retain(|agenda| {
            topology
                .origins
                .iter()
                .any(|origin| origin.station == agenda.station)
        });
        for origin in &topology.origins {
            if !self
                .agendas
                .iter()
                .any(|agenda| agenda.station == origin.station)
            {
                self.agendas.push(StationAgenda {
                    station: origin.station,
                    origin: origin.shape,
                    day,
                    service: 1.,
                    pending: Vec::new(),
                });
                let agenda = self.agendas.last_mut().unwrap();
                agenda.schedule(
                    day,
                    elapsed,
                    origin.weight as f32 * passenger_scale,
                    mode,
                    random,
                );
            }
        }
        let mut due = Vec::new();
        for agenda in &mut self.agendas {
            let Some(origin) = topology
                .origins
                .iter()
                .find(|origin| origin.station == agenda.station)
            else {
                continue;
            };
            if agenda.origin != origin.shape {
                agenda.origin = origin.shape;
                agenda.pending.clear();
                agenda.day = day;
                agenda.schedule(
                    day,
                    elapsed,
                    origin.weight as f32 * passenger_scale,
                    mode,
                    random,
                );
            }
            while agenda.day < day {
                agenda.day += 1;
                agenda.schedule(
                    agenda.day,
                    f64::from(agenda.day) * DAY_SECONDS,
                    origin.weight as f32 * passenger_scale,
                    mode,
                    random,
                );
            }
            let count = agenda
                .pending
                .partition_point(|birth| birth.at <= elapsed + 1e-9);
            for birth in agenda.pending.drain(..count) {
                if origin.weight > 0
                    && topology.available[Shape::ALL
                        .iter()
                        .position(|shape| *shape == birth.destination)
                        .unwrap()]
                {
                    due.push((agenda.station, birth.destination));
                }
            }
        }
        due
    }
}
impl StationAgenda {
    fn schedule(
        &mut self,
        day: u32,
        now: f64,
        scale: f32,
        mode: GameMode,
        random: &mut crate::game::random::Random,
    ) {
        use crate::game::state::DAY_SECONDS;
        let hour = ((now / DAY_SECONDS - f64::from(day)) * 24.).max(0.);
        // Station.get_PeepSpawnScale uses the service multiplier only in Zen and Sandbox.
        let scale = match mode {
            GameMode::Endless | GameMode::Creative => scale * self.service,
            GameMode::Normal | GameMode::Extreme => scale,
        };
        // Match the first-week easing in StationSchedule.CreateSpawns.
        let scale = if scale > 1. && day <= 6 {
            1. + (scale - 1.) * (day as f32 / 7.).sin()
        } else {
            scale
        };
        for entry in demand_profile::agenda(self.origin) {
            if entry.days & (1 << (day % 7)) == 0 {
                continue;
            }
            let count = entry.count * scale * demand_profile::tension(day, 0.08);
            // Always advance the RNG, including for integer counts.
            let amount = count.floor() as usize + usize::from(random.unit() < count.fract());
            if f64::from(entry.hour) <= hour {
                continue;
            }
            for index in 0..amount {
                self.pending.push(ScheduledBirth {
                    at: (f64::from(day) * 24. + f64::from(entry.hour) + 2. * index as f64) / 24.
                        * DAY_SECONDS,
                    destination: entry.destination,
                });
            }
        }
        self.pending.sort_by(|a, b| a.at.total_cmp(&b.at));
    }
}
impl PassengerDemand {
    /// Valid after the London calendar has observed the current topology.
    pub(crate) fn next_london_event(&self) -> f64 {
        self.calendar
            .agendas
            .iter()
            .map(|agenda| {
                let day = (f64::from(agenda.day) + 1.) * crate::game::state::DAY_SECONDS;
                agenda
                    .pending
                    .first()
                    .map_or(day, |birth| day.min(birth.at))
            })
            .fold(f64::INFINITY, f64::min)
    }

    /// Rebuild the current day in public station order, including births drawn
    /// earlier today whose service time is still in the future.
    pub fn london_forecast(
        &mut self,
        seed: u64,
        mode: GameMode,
        scale: f32,
        stations: impl Iterator<Item = (Entity, Shape)>,
    ) {
        let day = (self.elapsed / crate::game::state::DAY_SECONDS).floor() as u32;
        self.calendar.agendas = stations
            .map(|(station, origin)| StationAgenda {
                station,
                origin,
                day,
                service: 1.,
                pending: Vec::new(),
            })
            .collect();
        self.reseed_training(seed, mode, |_| scale);
    }

    pub(crate) fn order_forecast(&mut self, key: impl Fn(Entity) -> u64) {
        self.calendar
            .agendas
            .sort_by_cached_key(|agenda| key(agenda.station));
    }

    pub(crate) fn reseed_training(
        &mut self,
        seed: u64,
        mode: GameMode,
        scale: impl Fn(Entity) -> f32,
    ) {
        self.random = crate::game::random::Random::seeded(seed);
        for agenda in &mut self.calendar.agendas {
            // Keep service and elapsed time. A fractional draw made earlier today can
            // still have a future birth on the two-hour lattice.
            agenda.pending.clear();
            agenda.schedule(
                agenda.day,
                f64::from(agenda.day) * crate::game::state::DAY_SECONDS,
                scale(agenda.station),
                mode,
                &mut self.random,
            );
            agenda
                .pending
                .retain(|birth| birth.at > self.elapsed + 1e-9);
        }
    }

    pub(crate) fn remap_calendar_entities(
        &mut self,
        mut map: impl FnMut(Entity) -> Option<Entity>,
    ) {
        self.calendar.agendas.retain_mut(|agenda| {
            if let Some(station) = map(agenda.station) {
                agenda.station = station;
                true
            } else {
                false
            }
        });
    }
    pub(crate) fn retain_calendar_entities(&mut self, mut live: impl FnMut(Entity) -> bool) {
        self.calendar.agendas.retain(|agenda| live(agenda.station));
    }
    /// First pickup in one visit; later pickups in that visit add no service.
    pub(crate) fn record_first_pickup(&mut self, station: Entity) {
        if let Some(agenda) = self
            .calendar
            .agendas
            .iter_mut()
            .find(|agenda| agenda.station == station)
        {
            agenda.service = (agenda.service + 0.075).clamp(0.3, 5.);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{random::Random, state::DAY_SECONDS};

    #[test]
    fn training_fork_discards_future_births_and_keeps_station_service_and_time() {
        let mut demand = PassengerDemand::seeded(123);
        demand.elapsed = 7.5 * DAY_SECONDS;
        demand.calendar.agendas.push(StationAgenda {
            station: Entity::from_bits(1),
            origin: Shape::Circle,
            service: 1.4,
            day: 7,
            pending: vec![ScheduledBirth {
                at: demand.elapsed + 1.,
                destination: Shape::Circle,
            }],
        });
        demand.reseed_training(38, GameMode::Normal, |_| 1.);
        let agenda = &demand.calendar.agendas[0];
        assert_eq!(demand.elapsed, 7.5 * DAY_SECONDS);
        assert_eq!(agenda.service, 1.4);
        assert_eq!(agenda.day, 7);
        assert!(
            agenda
                .pending
                .iter()
                .any(|birth| birth.destination == Shape::Triangle)
        );
        assert!(
            agenda
                .pending
                .iter()
                .all(|birth| birth.at > demand.elapsed && birth.destination != Shape::Circle)
        );
    }

    #[test]
    fn station_service_changes_the_london_calendar_only_in_endless_and_creative() {
        let births = |mode, service| {
            let mut agenda = StationAgenda {
                station: Entity::from_bits(1),
                origin: Shape::Circle,
                day: 7,
                service,
                pending: Vec::new(),
            };
            let mut random = Random::seeded(42);
            for day in 7..14 {
                agenda.schedule(day, f64::from(day) * DAY_SECONDS, 1., mode, &mut random);
            }
            agenda
                .pending
                .into_iter()
                .map(|birth| (birth.at.to_bits(), birth.destination))
                .collect::<Vec<_>>()
        };
        let base = births(GameMode::Normal, 1.);
        for mode in [GameMode::Normal, GameMode::Extreme] {
            assert_eq!(births(mode, 0.3), base);
            assert_eq!(births(mode, 5.), base);
        }
        for mode in [GameMode::Endless, GameMode::Creative] {
            assert_eq!(births(mode, 1.), base);
            assert!(births(mode, 2.5).len() > base.len());
        }
    }

    #[test]
    fn monday_london_circle_births_follow_observed_native_hours_not_periodic_flows() {
        let station = Entity::from_bits(1);
        let mut agenda = StationAgenda {
            station,
            origin: Shape::Circle,
            day: 0,
            service: 1.,
            pending: Vec::new(),
        };
        agenda.schedule(0, 0., 1., GameMode::Normal, &mut Random::seeded(42));
        let square = agenda
            .pending
            .iter()
            .find(|birth| birth.destination == Shape::Square)
            .unwrap();
        let triangle = agenda
            .pending
            .iter()
            .find(|birth| birth.destination == Shape::Triangle)
            .unwrap();
        assert!((square.at - 7. / 24. * DAY_SECONDS).abs() < 1e-9);
        assert!((triangle.at - 16. / 24. * DAY_SECONDS).abs() < 1e-9);
        assert!(
            agenda
                .pending
                .iter()
                .all(|birth| !matches!(birth.destination, Shape::Star | Shape::Wedge))
        );
        assert_eq!(demand_profile::tension(7, 0.08), 1.016);
        assert_eq!(
            demand_profile::tension(168, 0.08),
            demand_profile::tension(700, 0.08)
        );
    }
    #[test]
    fn idle_calendar_still_observes_replacements_reshapes_and_due_births() {
        let mut topology = DemandTopology {
            origins: [1, 2]
                .map(|id| Origin {
                    station: Entity::from_bits(id),
                    shape: Shape::Circle,
                    weight: 1,
                })
                .into(),
            available: [true; 10],
            ..default()
        };
        let mut calendar = DemandCalendar::default();
        let mut random = Random::seeded(601);
        calendar.advance(0., &mut random, &topology, 1., GameMode::Normal);
        calendar.agendas.reverse();
        calendar.agendas[0].pending = vec![ScheduledBirth {
            at: 0.5,
            destination: Shape::Triangle,
        }];
        let saved = u64::from(random);
        assert!(
            calendar
                .advance(0.2, &mut random, &topology, 1., GameMode::Normal)
                .is_empty()
        );
        assert_eq!(u64::from(random), saved);
        assert_eq!(
            calendar.advance(0.5, &mut random, &topology, 1., GameMode::Normal),
            [(Entity::from_bits(2), Shape::Triangle)]
        );
        topology.origins[0].shape = Shape::Square;
        topology.origins[1].station = Entity::from_bits(3);
        calendar.advance(0.6, &mut random, &topology, 1., GameMode::Normal);
        assert_eq!(calendar.agendas[0].origin, Shape::Square);
        assert_eq!(calendar.agendas[1].station, Entity::from_bits(3));
    }

    #[test]
    fn fractional_draws_calendar_and_birth_order_survive_a_save_and_entity_remap() {
        let station = Entity::from_bits(1);
        let topology = DemandTopology {
            origins: vec![Origin {
                station,
                shape: Shape::Circle,
                weight: 1,
            }],
            available: [true; 10],
            ..default()
        };
        let mut demand = PassengerDemand::seeded(713);
        demand
            .calendar
            .advance(3., &mut demand.random, &topology, 1., GameMode::Normal);
        let mut restored: PassengerDemand =
            ron::from_str(&ron::to_string(&demand).unwrap()).unwrap();
        assert!(restored.calendar.save_valid());
        for tick in 1..=4200 {
            let at = 3. + tick as f64 / 60.;
            assert_eq!(
                demand
                    .calendar
                    .advance(at, &mut demand.random, &topology, 1., GameMode::Normal),
                restored.calendar.advance(
                    at,
                    &mut restored.random,
                    &topology,
                    1.,
                    GameMode::Normal
                )
            );
        }
        restored.remap_calendar_entities(|entity| Some(Entity::from_bits(entity.to_bits() + 10)));
        assert_eq!(restored.calendar.agendas[0].station, Entity::from_bits(11));
    }
}

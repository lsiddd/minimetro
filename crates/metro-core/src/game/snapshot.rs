//! Complete simulation snapshot. Presentation and derived routing caches are rebuilt.
use crate::game::{
    creative::{CreativeEditor, StationDemand},
    fleet::{Fleet, RollingStock, TrainTrail},
    interchanges::{Interchange, InterchangeStock},
    maps::MapSelection,
    modes::{Efficiency, ModeSelection},
    network::Network,
    passengers::{
        Onboard, Passenger, PassengerDemand, PassengerStats, PassengerStop, StationQueue,
    },
    progression::WeeklyProgress,
    simulation::{RailLeg, RetiringTrain, Train, TrainMotion},
    state::{GameClock, GameResult, GameState, Overcrowding},
    stations::{CityGenerator, Station},
    statistics::SessionHistory,
    terrain::{Terrain, TunnelBudget},
    transfers::PendingTransfer,
};
use bevy::{
    ecs::{
        entity::{EntityHashMap, EntityMapper, SceneEntityMapper},
        system::RunSystemOnce,
    },
    prelude::*,
};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Clone, Serialize, Deserialize)]
struct SavedStation {
    #[serde(with = "crate::game::serialization::entity")]
    id: Entity,
    object_id: Option<u64>,
    station: Station,
    queue: StationQueue,
    pressure: Overcrowding,
    interchange: bool,
    demand: Option<StationDemand>,
}
#[derive(Clone, Serialize, Deserialize)]
struct SavedTrain {
    #[serde(with = "crate::game::serialization::entity")]
    id: Entity,
    object_id: Option<u64>,
    train: Train,
    motion: TrainMotion,
    leg: RailLeg,
    // A public scenario can initially show the observed train slightly off its
    // inferred track. Exact in-memory forks preserve this unstepped pose.
    #[serde(skip)]
    pose: Option<Transform>,
    onboard: Onboard,
    stock: RollingStock,
    trail: TrainTrail,
    retiring: Option<RetiringTrain>,
    transfer: Option<PendingTransfer>,
    service: PassengerStop,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Snapshot {
    rules_version: u32,
    achievements: crate::game::records::AchievementProgress,
    score_scope: crate::game::records::ScoreScope,
    seed: crate::game::random::SessionSeed,
    object_ids: crate::game::commands::ObjectIds,
    stations: Vec<SavedStation>,
    trains: Vec<SavedTrain>,
    network: Network,
    fleet: Fleet,
    clock: GameClock,
    stats: PassengerStats,
    demand: PassengerDemand,
    generator: CityGenerator,
    weekly: WeeklyProgress,
    modes: ModeSelection,
    maps: MapSelection,
    efficiency: Efficiency,
    editor: CreativeEditor,
    terrain: Terrain,
    tunnels: TunnelBudget,
    interchanges: InterchangeStock,
    history: SessionHistory,
    speed: f32,
}
impl Snapshot {
    /// Resample hidden futures on a private training copy, keeping all live entities and timers.
    pub fn reseed_training(&mut self, mut seed: u64) {
        // SplitMix64 separates the four streams even for consecutive branch seeds.
        let mut next_seed = || {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let city = self.maps.active;
        let rules = city.rules();
        self.demand
            .reseed_training(next_seed(), self.modes.active, |id| {
                let weight = self
                    .stations
                    .iter()
                    .find(|s| s.id == id)
                    .and_then(|s| s.demand)
                    .unwrap_or_default()
                    .weight();
                weight as f32 * rules.passenger_scale
            });
        self.generator
            .reseed_training(next_seed(), next_seed(), rules.growth);
        self.weekly
            .reseed_training(next_seed(), city, self.network.unlocked);
    }

    pub fn capture(world: &mut World) -> Self {
        crate::game::commands::sync_object_ids(world);
        let mut stations = world
            .query::<(
                Entity,
                &Station,
                &StationQueue,
                &Overcrowding,
                Has<Interchange>,
                Option<&StationDemand>,
            )>()
            .iter(world)
            .map(
                |(id, station, queue, pressure, interchange, demand)| SavedStation {
                    id,
                    object_id: world
                        .get::<crate::game::commands::ObjectId>(id)
                        .map(|id| id.0),
                    station: station.clone(),
                    queue: queue.clone(),
                    pressure: pressure.clone(),
                    interchange,
                    demand: demand.copied(),
                },
            )
            .collect::<Vec<_>>();
        let mut trains = world
            .query::<(
                Entity,
                &Train,
                &TrainMotion,
                &RailLeg,
                &Onboard,
                &RollingStock,
                &TrainTrail,
                Option<&RetiringTrain>,
                Option<&PendingTransfer>,
                &PassengerStop,
            )>()
            .iter(world)
            .map(
                |(id, train, motion, leg, onboard, stock, trail, retiring, transfer, service)| {
                    SavedTrain {
                        id,
                        object_id: world
                            .get::<crate::game::commands::ObjectId>(id)
                            .map(|id| id.0),
                        train: train.clone(),
                        motion: *motion,
                        leg: leg.clone(),
                        pose: world.get::<Transform>(id).copied(),
                        onboard: onboard.clone(),
                        stock: stock.clone(),
                        trail: trail.clone(),
                        retiring: retiring.cloned(),
                        transfer: transfer.copied(),
                        service: service.clone(),
                    }
                },
            )
            .collect::<Vec<_>>();
        // Stable allocation order also preserves the simulation's deterministic tie breaks.
        stations.sort_by_key(|station| station.id.to_bits());
        trains.sort_by_key(|train| train.id.to_bits());
        let station_ids: HashSet<_> = stations.iter().map(|station| station.id).collect();
        let mut demand = world.resource::<PassengerDemand>().clone();
        demand.clocks.retain(|(id, _), _| station_ids.contains(id));
        demand.retain_calendar_entities(|id| station_ids.contains(&id));
        Self {
            rules_version: crate::game::RULES_VERSION,
            achievements: *world.resource::<crate::game::records::AchievementProgress>(),
            score_scope: world.resource::<crate::game::records::ScoreScope>().clone(),
            seed: *world.resource::<crate::game::random::SessionSeed>(),
            object_ids: world.resource::<crate::game::commands::ObjectIds>().clone(),
            stations,
            trains,
            network: world.resource::<Network>().clone(),
            fleet: world.resource::<Fleet>().clone(),
            clock: world.resource::<GameClock>().clone(),
            stats: world.resource::<PassengerStats>().clone(),
            demand,
            generator: world.resource::<CityGenerator>().clone(),
            weekly: world.resource::<WeeklyProgress>().clone(),
            modes: world.resource::<ModeSelection>().clone(),
            maps: world.resource::<MapSelection>().clone(),
            efficiency: world.resource::<Efficiency>().clone(),
            editor: world.resource::<CreativeEditor>().clone(),
            terrain: world.resource::<Terrain>().clone(),
            tunnels: world.resource::<TunnelBudget>().clone(),
            interchanges: world.resource::<InterchangeStock>().clone(),
            history: world.resource::<SessionHistory>().clone(),
            speed: world.resource::<Time<Virtual>>().relative_speed(),
        }
    }
    pub fn validate(&self) -> Result<(), String> {
        let finite = |v: f64| v.is_finite() && (0. ..=1e15).contains(&v);
        let passenger = |p: &Passenger| finite(p.distance) && finite(p.waiting);
        let station_ids = self.stations.iter().map(|s| s.id).collect::<HashSet<_>>();
        let all_ids = self
            .stations
            .iter()
            .map(|s| s.id)
            .chain(self.trains.iter().map(|t| t.id))
            .collect::<HashSet<_>>();
        let invalid = || Err("A partida contém dados inconsistentes".to_owned());
        let mut public_ids = HashSet::new();
        for id in self
            .stations
            .iter()
            .map(|s| s.object_id)
            .chain(self.trains.iter().map(|t| t.object_id))
            .flatten()
        {
            if id == 0 || !public_ids.insert(id) {
                return invalid();
            }
        }
        if !self
            .object_ids
            .valid_after(public_ids.iter().copied().max().unwrap_or(0))
        {
            return invalid();
        }
        if self.rules_version != crate::game::RULES_VERSION
            || self.stations.len() > 10_000
            || self.trains.len() > 10_000
            || all_ids.len() != self.stations.len() + self.trains.len()
            || !finite(self.clock.elapsed)
            || self.clock.elapsed > 1e8
            || ![1., 2.].contains(&self.speed)
            || !(1..=self.maps.active.rules().maximum_lines).contains(&self.network.unlocked)
            || self.network.selected >= self.network.unlocked
            || self.network.revision == u64::MAX
            || self
                .network
                .generations
                .iter()
                .any(|r| *r > self.network.revision)
            || self
                .network
                .link_revisions
                .iter()
                .enumerate()
                .any(|(index, links)| {
                    (!links.is_empty()
                        && links.len() != self.network.lines[index].connections().count())
                        || links.iter().any(|r| {
                            *r > self.network.revision || *r < self.network.generations[index]
                        })
                })
            || self.network.lines.iter().any(|line| {
                line.stops.len() > 10_000
                    || line.stops.iter().any(|id| !station_ids.contains(id))
                    || line.stops.iter().collect::<HashSet<_>>().len() != line.stops.len()
                    || (line.closed && line.stops.len() < 3)
            })
            || self.fleet.shinkansens > self.fleet.locomotives
            || self
                .trains
                .iter()
                .filter(|t| t.motion.shinkansen == Some(true))
                .count()
                > self.fleet.shinkansens
            || self.fleet.serviced.iter().any(|(line, generation)| {
                self.network
                    .generations
                    .get(*line)
                    .is_none_or(|current| generation > current)
            })
            || self.trains.len() > self.fleet.locomotives
            || self
                .trains
                .iter()
                .try_fold(0usize, |total, t| total.checked_add(t.stock.carriages))
                .is_none_or(|total| total > self.fleet.carriages)
            || !self.weekly.save_valid()
            || !self.generator.save_valid()
            || !self.demand.save_valid()
            || !self.efficiency.save_valid()
            || self
                .demand
                .clocks
                .keys()
                .any(|(id, _)| !station_ids.contains(id))
            || self.stats.delivered > self.stats.generated
            || ![
                self.stats.delivered_distance,
                self.stats.train_distance,
                self.stats.delivered_waiting,
            ]
            .into_iter()
            .all(finite)
            || self.editor.displaced.len() > 1_000_000
            || !self.editor.displaced.iter().all(passenger)
            || self.history.days.len() > 100_000
            || self
                .history
                .days
                .windows(2)
                .any(|days| days[0].day >= days[1].day)
            || self.history.days.iter().any(|day| {
                day.day == 0
                    || ![
                        day.delivered_distance,
                        day.train_distance,
                        day.delivered_waiting,
                        day.track_length,
                    ]
                    .into_iter()
                    .all(finite)
            })
        {
            return invalid();
        }
        for s in &self.stations {
            if !s.station.position.is_finite()
                || s.station.position.abs().max_element() > 1e6
                || s.queue.passengers.len() > 1_000_000
                || !s.queue.passengers.iter().all(passenger)
                || !(0. ..=47.).contains(&s.pressure.seconds)
                || !s.pressure.seconds.is_finite()
                || s.queue.capacity > 1_000_000
            {
                return invalid();
            }
        }
        for t in &self.trains {
            if !t.service.save_valid()
                || !t.service.matches_onboard(&t.onboard)
                || t.service
                    .station
                    .is_some_and(|id| !station_ids.contains(&id))
                || t.train.line >= 7
                || t.train.track_revision > self.network.revision
                || !t.motion.speed.is_finite()
                || !(0. ..=t.motion.max_speed()).contains(&t.motion.speed)
                || ![-1, 1].contains(&t.train.direction)
                || !t.train.distance.is_finite()
                || !(0. ..=t.leg.path.length() + 0.01).contains(&t.train.distance)
                || !finite(t.train.dwell as f64)
                || !station_ids.contains(&t.leg.from)
                || !station_ids.contains(&t.leg.to)
                || t.stock.carriages > 1_000_000
                || t.stock
                    .carriages
                    .checked_add(1)
                    .and_then(|units| units.checked_mul(crate::game::passengers::TRAIN_CAPACITY))
                    != Some(t.onboard.capacity)
                || !t.onboard.passengers.iter().all(passenger)
                || !t.onboard.valid_seating()
                || !t.trail.save_valid()
            {
                return invalid();
            }
            if let Some(PendingTransfer::Locomotive(Some(p), revision, _)) = t.transfer
                && (p.line >= 7
                    || revision > self.network.revision
                    || !p.distance.is_finite()
                    || p.distance < 0.)
            {
                return invalid();
            }
        }
        if let Some(river) = &self.terrain.river
            && (river.centers.len() < 2
                || river.centers.len() > 100_000
                || (!river.ribbon.is_empty() && river.ribbon.len() != river.centers.len())
                || (!river.widths.is_empty() && river.widths.len() != river.centers.len())
                || !finite(river.half_width as f64)
                || river.widths.iter().any(|v| !finite(*v as f64))
                || river
                    .islands
                    .iter()
                    .any(|island| island.outline.len() < 3 || island.outline.len() > 100_000))
        {
            return invalid();
        }
        Ok(())
    }
    pub fn restore(mut self, world: &mut World) {
        // Validation must finish before any live state is replaced.
        let old = world
            .query_filtered::<Entity, Or<(With<Station>, With<Train>)>>()
            .iter(world)
            .collect::<Vec<_>>();
        for id in old {
            world.despawn(id);
        }
        let mut entities = EntityHashMap::default();
        let mut ordered = self
            .stations
            .iter()
            .map(|s| s.id)
            .chain(self.trains.iter().map(|t| t.id))
            .collect::<Vec<_>>();
        ordered.sort_by_key(|id| id.to_bits());
        let mut allocated = (0..ordered.len())
            .map(|_| world.spawn_empty().id())
            .collect::<Vec<_>>();
        allocated.sort_by_key(|id| id.to_bits());
        for (old, new) in ordered.into_iter().zip(allocated) {
            entities.insert(old, new);
        }
        SceneEntityMapper::world_scope(&mut entities, world, |world, mapper| {
            self.restore_objects(world, mapper);
        });
        self.restore_resources(world);
    }

    /// Restore into a fresh headless world whose game entities have already
    /// been replayed at the same indices and generations as the source world.
    /// Historical train references can retain their original identity here.
    pub fn restore_to_existing_entities(mut self, world: &mut World) {
        self.restore_objects(world, &mut ());
        self.restore_resources(world);
    }

    fn restore_objects(&mut self, world: &mut World, mapper: &mut impl EntityMapper) {
        fn map_passenger(p: &mut Passenger, mapper: &mut impl EntityMapper) {
            p.last_train = p.last_train.map(|id| mapper.get_mapped(id));
        }
        for line in &mut self.network.lines {
            for stop in &mut line.stops {
                *stop = mapper.get_mapped(*stop);
            }
        }
        self.demand
            .remap_calendar_entities(|id| Some(mapper.get_mapped(id)));
        self.demand.clocks = std::mem::take(&mut self.demand.clocks)
            .into_iter()
            .map(|((id, shape), time)| ((mapper.get_mapped(id), shape), time))
            .collect();
        for s in &mut self.stations {
            for p in &mut s.queue.passengers {
                map_passenger(p, mapper);
            }
        }
        for p in &mut self.editor.displaced {
            map_passenger(p, mapper);
        }
        for t in &mut self.trains {
            t.service.station = t.service.station.map(|id| mapper.get_mapped(id));
            if let Some(withdrawal) = &mut t.service.withdrawal {
                for p in &mut withdrawal.passengers {
                    map_passenger(p, mapper);
                }
            }
            t.leg.from = mapper.get_mapped(t.leg.from);
            t.leg.to = mapper.get_mapped(t.leg.to);
            for p in &mut t.onboard.passengers {
                map_passenger(p, mapper);
            }
            match &mut t.transfer {
                Some(PendingTransfer::Locomotive(Some(p), _, _)) => {
                    p.from = mapper.get_mapped(p.from);
                    p.to = mapper.get_mapped(p.to);
                }
                Some(PendingTransfer::Carriage {
                    target: Some(id), ..
                }) => *id = mapper.get_mapped(*id),
                _ => {}
            }
        }
        for s in self.stations.drain(..) {
            let mut entity = world.entity_mut(mapper.get_mapped(s.id));
            entity.insert((s.station, s.queue, s.pressure));
            if let Some(id) = s.object_id {
                entity.insert(crate::game::commands::ObjectId(id));
            }
            if s.interchange {
                entity.insert(Interchange);
            }
            if let Some(demand) = s.demand {
                entity.insert(demand);
            }
        }
        for t in self.trains.drain(..) {
            let (position, angle) = t.leg.path.sample(t.train.distance);
            let mut entity = world.entity_mut(mapper.get_mapped(t.id));
            if let Some(id) = t.object_id {
                entity.insert(crate::game::commands::ObjectId(id));
            }
            entity.insert((
                t.train,
                t.motion,
                t.leg,
                t.onboard,
                t.stock,
                t.trail,
                t.service,
                t.pose.unwrap_or_else(|| {
                    Transform::from_translation(position.extend(4.))
                        .with_rotation(Quat::from_rotation_z(angle))
                }),
            ));
            if let Some(retiring) = t.retiring {
                entity.insert(retiring);
            }
            if let Some(transfer) = t.transfer {
                entity.insert(transfer);
            }
        }
    }

    fn restore_resources(mut self, world: &mut World) {
        if let Some(achievements) =
            world.get_resource::<crate::game::records::AchievementProgress>()
        {
            self.achievements.london_one_tunnel |= achievements.london_one_tunnel;
        }
        world.insert_resource(self.achievements);
        world.insert_resource(self.score_scope);
        world.insert_resource(self.object_ids);
        // Derived memoization must belong to its own world after an in-memory fork.
        self.network.track_cache = default();
        world.insert_resource(self.network);
        world.insert_resource(self.seed);
        world.insert_resource(self.fleet);
        world.insert_resource(self.clock);
        world.insert_resource(self.stats);
        world.insert_resource(self.demand);
        world.insert_resource(self.generator);
        world.insert_resource(self.weekly);
        world.insert_resource(self.modes);
        world.insert_resource(self.maps);
        world.insert_resource(self.efficiency);
        world.insert_resource(self.editor);
        world.insert_resource(self.terrain);
        world.insert_resource(self.tunnels);
        world.insert_resource(self.interchanges);
        world.insert_resource(self.history);
        world.insert_resource(GameResult::default());
        world.insert_resource(crate::game::fleet::StockReservations::default());
        world.insert_resource(crate::game::pathfinding::Routing::default());
        // Callers can query stock before the next PostUpdate, including on an exact fork.
        world.init_resource::<super::fleet::FleetUsage>();
        world.init_resource::<super::interchanges::InterchangeUsage>();
        world.init_resource::<super::terrain::TunnelUsage>();
        world
            .run_system_once(super::fleet::update_usage)
            .expect("restored fleet resources");
        world
            .run_system_once(super::interchanges::update_usage)
            .expect("restored interchange resources");
        world
            .run_system_once(super::terrain::update_usage)
            .expect("restored terrain resources");
        world
            .resource_mut::<crate::game::state::SessionStatus>()
            .started = true;
        world
            .resource_mut::<Time<Virtual>>()
            .set_relative_speed(self.speed);
        // Remain frozen on the main menu until the player chooses Continue.
        world
            .resource_mut::<NextState<GameState>>()
            .set(GameState::Menu);
    }
}

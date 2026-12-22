//! Approximate independent scenarios reconstructed solely from public data.
//!
//! This bootstrap prior is deliberately not advertised as an exact conditional
//! posterior. A belief filter can provide multiple public-history hypotheses;
//! their worlds may be checkpointed internally, never copied from the real game.
mod trains;

use super::{
    Simulator,
    observation::{
        PublicObservation, PublicStation, PublicViewport, canonical_view_size, in_view, view_scale,
    },
};
use crate::application::passenger_view::{queue_glyph_position_for, queue_visible_limit};
use crate::game::{
    commands::{ActionPlan, ObjectId, sync_object_ids, validate_plan},
    fleet::Fleet,
    interchanges::{Interchange, InterchangeStock},
    modes::{Efficiency, GameMode},
    network::{Line, Network},
    passengers::{Passenger, PassengerDemand, PassengerStats, StationQueue, TRAIN_CAPACITY},
    progression::{Upgrade, WEEK_SECONDS, WEEKLY_GRACE_SECONDS, WeeklyProgress},
    random::Random,
    simulation::Train,
    state::{GameClock, GameResult, GameState, Overcrowding},
    stations::{CityGenerator, Shape, Station},
    terrain::{Terrain, TunnelBudget},
};
use bevy::prelude::*;
use std::collections::{BTreeSet, HashMap, HashSet};

const MAX_STATIONS: usize = 10_000;

pub struct ScenarioFactory;
impl ScenarioFactory {
    /// Validate all public input before a batch sends replacements to owners.
    pub fn validate_public(observation: &PublicObservation) -> Result<(), String> {
        validate(observation).map(|_| ())
    }
    /// Check ranked alternatives against one hypothesis of the trains' occupied rails.
    /// Each staged command sees the same unmodified reconstruction at the observation tick.
    pub fn first_valid_plan(
        observation: &PublicObservation,
        own_seed: u64,
        plans: &[ActionPlan],
    ) -> Result<Option<usize>, String> {
        let mut scenario = Self::from_public(observation, own_seed)?;
        Ok(plans
            .iter()
            .position(|plan| validate_plan(scenario.app.world_mut(), plan).accepted))
    }

    /// Own seed controls all latent assumptions. No live World or checkpoint is accepted.
    pub fn from_public(
        observation: &PublicObservation,
        own_seed: u64,
    ) -> Result<Simulator, String> {
        let offers = validate(observation)?;
        let mut simulator = Simulator::with_map_mode(own_seed, observation.map, observation.mode);
        simulator.set_tick(observation.tick);
        let world = simulator.app.world_mut();
        let old = world
            .query_filtered::<Entity, Or<(With<Station>, With<Train>)>>()
            .iter(world)
            .collect::<Vec<_>>();
        for id in old {
            world.despawn(id);
        }
        let mut random = Random::seeded(own_seed ^ 0xa0761d6478bd642f);
        let mut ids = HashMap::new();
        let mut waiting = 0;
        let elapsed = public_elapsed(observation);
        let scale = view_scale(observation.map, observation.mode, elapsed);
        let size = canonical_view_size(observation.map);
        let view = PublicViewport {
            width: size.x,
            height: size.y,
            mobile: false,
        };
        for station in &observation.stations {
            let pressure = if station.pressure == 0. && station.queue.is_empty() {
                0.
            } else if station.pressure >= 1. {
                // The full ring censors the two-second rescue window.
                45. + random.unit() * 2.
            } else {
                let low = ((station.pressure - 1. / 128.).max(0.)) * 45.;
                let high = ((station.pressure + 1. / 128.).min(1.)) * 45.;
                low + random.unit() * (high - low)
            };
            let rules = observation.map.rules();
            let capacity = if station.interchange {
                rules.interchange_capacity
            } else {
                rules.station_capacity
            };
            let queue = public_queue(
                station,
                capacity,
                rules.station_capacity,
                scale,
                view,
                &mut random,
            );
            waiting += queue.passengers.len();
            let mut entity = world.spawn((
                ObjectId(station.id),
                Station {
                    shape: station.shape,
                    position: Vec2::new(station.x, station.y),
                },
                queue,
                Overcrowding { seconds: pressure },
            ));
            if station.interchange {
                entity.insert(Interchange);
            }
            ids.insert(station.id, entity.id());
        }
        add_offscreen_stops(world, observation, &mut ids, &mut random)?;
        let mut network = Network::for_reconstruction(observation.stock.unlocked_lines);
        for line in &observation.lines {
            let route = Line {
                stops: line.stops.iter().map(|id| ids[id]).collect(),
                closed: line.closed,
            };
            if !network.replace_line(line.index, route, observation.mode) {
                return Err("invalid public line".into());
            }
        }
        let generations = network.generations;
        world.insert_resource(network);
        let mut pending = Vec::new();
        for train in &observation.trains {
            if let Some(id) = trains::restore(world, train, observation, &ids, &mut random)? {
                pending.push(id);
            }
        }
        trains::restore_transfers(world, pending, observation, &mut random);
        let used_trains = observation.trains.len();
        let carriages = observation
            .trains
            .iter()
            .map(|t| t.carriages)
            .sum::<usize>();
        // Creative totals are fixed even when offscreen vehicles or sampled
        // terrain make the scenario's allocated counts differ from the source.
        let total_stock = |available: usize, allocated: usize| {
            if observation.mode == GameMode::Creative {
                Ok(crate::game::creative::UNLIMITED)
            } else {
                available
                    .checked_add(allocated)
                    .ok_or("scenario stock total overflow")
            }
        };
        world.insert_resource(Fleet {
            shinkansens: observation
                .stock
                .shinkansens
                .checked_add(observation.trains.iter().filter(|t| t.shinkansen).count())
                .ok_or("scenario shinkansen total overflow")?,
            locomotives: total_stock(observation.stock.locomotives, used_trains)?,
            carriages: total_stock(observation.stock.carriages, carriages)?,
            serviced: observation
                .lines
                .iter()
                .filter(|line| line.stops.len() >= 2)
                .map(|line| (line.index, generations[line.index]))
                .collect(),
        });
        let used_tunnels = simulator.observation_cache.used_tunnels(world);
        world.insert_resource(TunnelBudget {
            total: total_stock(observation.stock.tunnels, used_tunnels)?,
        });
        world.insert_resource(InterchangeStock {
            total: total_stock(
                observation.stock.interchanges,
                observation
                    .stations
                    .iter()
                    .filter(|s| s.interchange)
                    .count(),
            )?,
        });
        let riding = observation
            .trains
            .iter()
            .flat_map(|t| &t.passengers)
            .map(Vec::len)
            .sum::<usize>();
        world.insert_resource(PassengerStats {
            delivered: observation.score,
            generated: observation
                .score
                .checked_add((waiting + riding) as u64)
                .ok_or("scenario passenger total overflow")?,
            ..default()
        });
        world.insert_resource(GameClock { elapsed });
        world.insert_resource(Efficiency::from_public_score(observation.score, elapsed));
        let [demand, placement, growth, weekly_seed] = crate::game::random::future_seeds(own_seed);
        let mut passengers = PassengerDemand::public_scenario_prior(demand, elapsed);
        if observation.map == crate::game::maps::CityMap::London {
            passengers.london_forecast(
                demand,
                observation.mode,
                observation.map.rules().passenger_scale,
                observation.stations.iter().map(|s| (ids[&s.id], s.shape)),
            );
        }
        world.insert_resource(passengers);
        world.insert_resource(CityGenerator::public_scenario_prior(
            placement,
            growth,
            elapsed,
            observation.map,
            observation
                .stations
                .iter()
                .filter(|s| s.shape == Shape::Square)
                .count() as u32,
        ));
        let mut weekly = WeeklyProgress::seeded(weekly_seed);
        weekly.week = (elapsed / WEEK_SECONDS).floor() as u32 + 1;
        if observation.map == crate::game::maps::CityMap::London
            && observation.mode == GameMode::Normal
        {
            weekly.chosen[Upgrade::Interchange.index()] =
                world.resource::<InterchangeStock>().total;
            if weekly.week > 1 && offers.is_none() {
                weekly.grace_remaining =
                    (WEEKLY_GRACE_SECONDS - (elapsed % WEEK_SECONDS) as f32).max(0.);
            }
        }
        weekly.offers = offers;
        if weekly.offers == Some([Upgrade::Locomotives, Upgrade::Shinkansen]) {
            // An independent scenario prior; the hidden upgrade draw is not observed.
            weekly.pending_upgrades = Some([Upgrade::Carriage, Upgrade::Tunnels]);
        }
        world.insert_resource(weekly);
        let state = if observation.terminal {
            GameState::GameOver
        } else if !observation.upgrade_offers.is_empty() {
            GameState::Upgrade
        } else {
            GameState::Playing
        };
        world.insert_resource(State::new(state));
        world.insert_resource(NextState::<GameState>::Unchanged);
        if observation.terminal {
            world.insert_resource(GameResult {
                station: observation
                    .stations
                    .first()
                    .and_then(|station| ids.get(&station.id).copied())
                    .or_else(|| {
                        ids.iter()
                            .min_by_key(|(id, _)| **id)
                            .map(|(_, entity)| *entity)
                    }),
                delivered: observation.score,
                days: (elapsed / crate::game::state::DAY_SECONDS) as u32 + 1,
            });
        }
        sync_object_ids(world);
        Ok(simulator)
    }
}
fn public_queue(
    station: &PublicStation,
    capacity: usize,
    base: usize,
    scale: f32,
    view: PublicViewport,
    random: &mut Random,
) -> StationQueue {
    if station.pressure <= 0. || station.queue.is_empty() {
        return StationQueue::from_passengers(
            station.queue.iter().copied().map(Passenger::new).collect(),
            capacity,
        );
    }
    // At the edge of the map some FIFO slots are outside the sensor. Fill
    // only clipped slots up to the first overflow, preserving every visible glyph.
    let mut visible = station.queue.iter().copied();
    let mut passengers = std::collections::VecDeque::with_capacity(station.queue.len());
    for i in 0..queue_visible_limit(capacity, base, view.mobile) {
        if i > capacity && visible.len() == 0 {
            break;
        }
        let point = Vec2::new(station.x, station.y)
            + queue_glyph_position_for(i, station.interchange, capacity, view.mobile);
        let dest = if in_view(point, scale, view) {
            let Some(glyph) = visible.next() else { break };
            glyph
        } else {
            station.queue[random.index(station.queue.len())]
        };
        passengers.push_back(Passenger::new(dest));
    }
    passengers.extend(visible.map(Passenger::new));
    StationQueue::from_passengers(passengers, capacity)
}

// The sensor rounds seconds to tenths. A matching public tick resolves the
// departure pulse and end-of-week boundary without reading any private clock.
fn public_elapsed(obs: &PublicObservation) -> f64 {
    let displayed = f64::from(obs.elapsed_seconds);
    let elapsed = obs.tick as f64 * super::simulator::TICK_DURATION.as_secs_f64();
    if (elapsed - displayed).abs() <= 0.05 + f64::from(f32::EPSILON) * displayed {
        elapsed
    } else {
        displayed
    }
}

/// Routes expose stop IDs even where the sensor cannot see position, shape or queue.
/// Use a seeded prior for those stations, keeping shared stops and loop edges intact.
fn add_offscreen_stops(
    world: &mut World,
    obs: &PublicObservation,
    ids: &mut HashMap<u64, Entity>,
    random: &mut Random,
) -> Result<(), String> {
    let mut missing: BTreeSet<_> = obs
        .lines
        .iter()
        .flat_map(|line| line.stops.iter().copied())
        .filter(|id| !ids.contains_key(id))
        .collect();
    // A train can remain visible on an occupied rail after its route is erased.
    // Its latent endpoints may both be outside the viewport.
    if !obs.trains.is_empty() && ids.len() + missing.len() < 2 {
        let vehicle_ids: HashSet<_> = obs.trains.iter().map(|train| train.id).collect();
        for candidate in 1.. {
            if !ids.contains_key(&candidate) && !vehicle_ids.contains(&candidate) {
                missing.insert(candidate);
            }
            if ids.len() + missing.len() == 2 {
                break;
            }
        }
    }
    if missing.is_empty() {
        return Ok(());
    }

    let scale = view_scale(obs.map, obs.mode, public_elapsed(obs));
    let mut occupied: Vec<_> = obs.stations.iter().map(|s| Vec2::new(s.x, s.y)).collect();
    let half = occupied.iter().fold(
        canonical_view_size(obs.map) * scale * 0.5,
        |bounds, point| bounds.max(point.abs()),
    );
    let rules = obs.map.rules();
    let padding = rules.station_spacing * (missing.len() as f32).sqrt().max(2.);
    let bounds = half + Vec2::splat(padding);
    for id in missing {
        let position = crate::game::placement::find_position_where(
            random,
            &occupied,
            world.resource::<Terrain>(),
            bounds,
            rules.station_spacing,
            |point| point.abs().cmpgt(half).any(),
        )
        .ok_or("could not place offscreen scenario station")?;
        let shape = [Shape::Circle, Shape::Triangle][random.index(2)];
        let entity = world
            .spawn((ObjectId(id), Station { shape, position }, rules.queue()))
            .id();
        ids.insert(id, entity);
        occupied.push(position);
    }
    Ok(())
}

fn validate(obs: &PublicObservation) -> Result<Option<[Upgrade; 2]>, String> {
    if obs.rules_version != crate::game::RULES_VERSION {
        return Err(
            "public scenario rules mismatch; reconstruct from a current observation".into(),
        );
    }
    let fail = || Err("invalid public scenario observation".to_owned());
    if obs.schema_version != 2
        || !obs.elapsed_seconds.is_finite()
        || obs.elapsed_seconds < 0.
        || obs.elapsed_seconds > 1e8
        || obs.stations.len() > MAX_STATIONS
        || obs.trains.len() > 10_000
        || obs.lines.len() > 7
        || !(1..=obs.map.rules().maximum_lines).contains(&obs.stock.unlocked_lines)
        || !matches!(obs.upgrade_offers.len(), 0 | 2)
    {
        return fail();
    }
    // Track geometry in saved worlds supports finite coordinates within this range.
    let valid_position = |x: f32, y: f32| x.abs() <= 1e6 && y.abs() <= 1e6;
    // Leave room for the allocator beyond every ID already exposed by the sensor.
    let valid_id = |id: u64| id != 0 && id < u64::MAX - 1;
    let mut all_ids = HashSet::new();
    for s in &obs.stations {
        if !valid_id(s.id)
            || !all_ids.insert(s.id)
            || !valid_position(s.x, s.y)
            || !s.pressure.is_finite()
            || !(0. ..=1.).contains(&s.pressure)
            || s.queue.len() > 1_000_000
        {
            return fail();
        }
    }
    let mut lines = HashSet::new();
    for line in &obs.lines {
        if line.index >= obs.stock.unlocked_lines
            || !lines.insert(line.index)
            || line.stops.len() > MAX_STATIONS
            || line.stops.iter().any(|id| !valid_id(*id))
            || line.stops.iter().collect::<HashSet<_>>().len() != line.stops.len()
            || (line.closed && line.stops.len() < 3)
        {
            return fail();
        }
        all_ids.extend(line.stops.iter().copied());
        if all_ids.len() > MAX_STATIONS {
            return fail();
        }
    }
    for t in &obs.trains {
        if !valid_id(t.id)
            || !all_ids.insert(t.id)
            || t.line >= obs.stock.unlocked_lines
            || !valid_position(t.x, t.y)
            || !t.angle.is_finite()
            || t.carriages.checked_add(1) != Some(t.passengers.len())
            || t.passengers.iter().any(|unit| unit.len() > TRAIN_CAPACITY)
            || t.service.as_ref().is_some_and(|service| {
                !(0. ..=1.).contains(&service.progress)
                    || !(0. ..=crate::game::motion::VehicleKind::Shinkansen
                        .definition()
                        .max_speed)
                        .contains(&service.speed)
                    || service.from.is_some() && service.from == service.to
            })
        {
            return fail();
        }
    }
    match obs.upgrade_offers.as_slice() {
        [] => Ok(None),
        [first, second] if !obs.terminal && obs.mode != GameMode::Creative => {
            use serde::{
                Deserialize,
                de::value::{Error, StrDeserializer},
            };
            let parse = |name: &str| {
                Upgrade::deserialize(StrDeserializer::<Error>::new(name))
                    .map_err(|error| error.to_string())
            };
            Ok(Some([parse(first)?, parse(second)?]))
        }
        _ => fail(),
    }
}

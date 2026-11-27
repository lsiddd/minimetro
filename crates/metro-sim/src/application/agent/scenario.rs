//! Approximate independent scenarios reconstructed solely from public data.
//!
//! This bootstrap prior is deliberately not advertised as an exact conditional
//! posterior. A belief filter can provide multiple public-history hypotheses;
//! their worlds may be checkpointed internally, never copied from the real game.
use super::{
    Simulator,
    observation::{PublicObservation, canonical_view_size, view_scale},
};
use crate::game::{
    commands::{ObjectId, sync_object_ids},
    fleet::{Fleet, RollingStock, TrainTrail},
    interchanges::{Interchange, InterchangeStock},
    modes::{Efficiency, GameMode},
    motion::{MAX_SPEED, TrainMotion},
    network::{Line, Network},
    passengers::{
        Onboard, Passenger, PassengerDemand, PassengerStats, StationQueue, TRAIN_CAPACITY,
    },
    progression::{Upgrade, WEEK_SECONDS, WeeklyProgress},
    random::Random,
    simulation::{RailLeg, Train},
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
        for station in &observation.stations {
            let pressure = if station.pressure >= 1. {
                // The full ring censors the two-second rescue window.
                45. + random.unit() * 2.
            } else {
                let low = ((station.pressure - 1. / 128.).max(0.)) * 45.;
                let high = ((station.pressure + 1. / 128.).min(1.)) * 45.;
                low + random.unit() * (high - low)
            };
            let mut entity = world.spawn((
                ObjectId(station.id),
                Station {
                    shape: station.shape,
                    position: Vec2::new(station.x, station.y),
                },
                StationQueue::from_passengers(
                    station.queue.iter().copied().map(Passenger::new).collect(),
                    if station.interchange {
                        observation.map.rules().interchange_capacity
                    } else {
                        observation.map.rules().station_capacity
                    },
                ),
                Overcrowding { seconds: pressure },
            ));
            if station.interchange {
                entity.insert(Interchange);
            }
            ids.insert(station.id, entity.id());
        }
        add_offscreen_stops(world, observation, &mut ids, &mut random)?;
        let mut network = Network::default();
        network.unlocked = observation.stock.unlocked_lines;
        for line in &observation.lines {
            network.lines[line.index] = Line {
                stops: line.stops.iter().map(|id| ids[id]).collect(),
                closed: line.closed,
            };
        }
        world.insert_resource(network);
        for train in &observation.trains {
            let point = Vec2::new(train.x, train.y);
            let heading = Vec2::from_angle(train.angle);
            let mut best = None;
            let line = &world.resource::<Network>().lines[train.line];
            let edges = line.connections().collect::<Vec<_>>();
            for (a, b) in edges {
                for (from, to, direction) in [(a, b, 1), (b, a, -1)] {
                    let Some(path) = crate::game::tracks::path_for(
                        world.resource::<Network>(),
                        train.line,
                        from,
                        to,
                        |id| world.get::<Station>(id).map(|s| s.position),
                    ) else {
                        continue;
                    };
                    let (distance, error) = path.project(point);
                    let (_, angle) = path.sample(distance);
                    let mismatch = error + (1. - heading.dot(Vec2::from_angle(angle))) * 30.;
                    if best
                        .as_ref()
                        .is_none_or(|(score, _, _, _, _, _)| mismatch < *score)
                    {
                        best = Some((mismatch, from, to, distance, direction, path));
                    }
                }
            }
            let Some((_, from, to, distance, direction, path)) = best else {
                continue;
            };
            let at_station = distance < 1. || path.length() - distance < 1.;
            let mut trail = TrainTrail::default();
            trail.record(0., point, train.angle);
            world.spawn((
                ObjectId(train.id),
                Train {
                    line: train.line,
                    distance,
                    direction,
                    dwell: if at_station {
                        random.unit() * crate::game::simulation::STATION_DWELL
                    } else {
                        0.
                    },
                },
                TrainMotion {
                    speed: if at_station {
                        0.
                    } else {
                        random.unit()
                            * if train.shinkansen {
                                metro_core::game::motion::VehicleKind::Shinkansen
                                    .definition()
                                    .max_speed
                            } else {
                                MAX_SPEED
                            }
                    },
                    stop_at_next: false,
                    shinkansen: Some(train.shinkansen),
                    kind: None,
                },
                RailLeg { from, to, path },
                RollingStock {
                    carriages: train.carriages,
                },
                Onboard {
                    capacity: TRAIN_CAPACITY * (train.carriages + 1),
                    passengers: train
                        .passengers
                        .iter()
                        .enumerate()
                        .flat_map(|(unit, seats)| {
                            seats.iter().map(move |&destination| {
                                let mut passenger = Passenger::new(destination);
                                passenger.unit = Some(unit);
                                passenger
                            })
                        })
                        .collect(),
                },
                trail,
                Transform::from_xyz(train.x, train.y, 4.)
                    .with_rotation(Quat::from_rotation_z(train.angle)),
            ));
        }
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
                .map(|line| line.index)
                .collect(),
        });
        let positions = world
            .query::<(Entity, &Station)>()
            .iter(world)
            .map(|(id, s)| (id, s.position))
            .collect();
        let occupied = world
            .query::<(&Train, &RailLeg)>()
            .iter(world)
            .map(|(t, l)| (t.line, l.from, l.to, l.path.clone()))
            .collect::<Vec<_>>();
        let used_tunnels = crate::game::terrain::allocations(
            world.resource::<Terrain>(),
            world.resource::<Network>(),
            None,
            &positions,
            &occupied,
        )
        .len();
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
        let waiting = observation
            .stations
            .iter()
            .map(|s| s.queue.len())
            .sum::<usize>();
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
        let elapsed = f64::from(observation.elapsed_seconds);
        world.insert_resource(GameClock { elapsed });
        world.insert_resource(Efficiency::from_public_score(observation.score, elapsed));
        world.insert_resource(PassengerDemand::public_scenario_prior(
            own_seed ^ 0xe7037ed1a0b428db,
            observation.elapsed_seconds,
        ));
        world.insert_resource(CityGenerator::public_scenario_prior(
            own_seed ^ 0x8ebc6af09c88c6e3,
            observation.elapsed_seconds,
            observation.map,
            observation
                .stations
                .iter()
                .filter(|s| s.shape == Shape::Square)
                .count() as u32,
        ));
        let mut weekly = WeeklyProgress::seeded(own_seed ^ 0x589965cc75374cc3);
        weekly.week = (f64::from(observation.elapsed_seconds) / WEEK_SECONDS).floor() as u32 + 1;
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
                days: (f64::from(observation.elapsed_seconds) / crate::game::state::DAY_SECONDS)
                    as u32
                    + 1,
            });
        }
        sync_object_ids(world);
        Ok(simulator)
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
    let missing: BTreeSet<_> = obs
        .lines
        .iter()
        .flat_map(|line| line.stops.iter().copied())
        .filter(|id| !ids.contains_key(id))
        .collect();
    if missing.is_empty() {
        return Ok(());
    }

    let scale = view_scale(obs.map, obs.mode, f64::from(obs.elapsed_seconds));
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

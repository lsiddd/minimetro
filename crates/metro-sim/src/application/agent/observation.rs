//! Semantic projection of visible glyphs and HUD values, without hidden dynamics.
use crate::application::passenger_view::{queue_glyph_position_for, queue_visible_limit};
use crate::game::{
    commands::{ObjectId, sync_object_ids},
    fleet::{Fleet, RollingStock, TrainTrail},
    interchanges::{Interchange, InterchangeStock},
    maps::{CityMap, MapSelection},
    modes::{GameMode, ModeSelection},
    network::Network,
    passengers::{Onboard, PassengerStats, StationQueue},
    progression::WeeklyProgress,
    simulation::{RailLeg, Train},
    state::{GameClock, GameState, Overcrowding},
    stations::{Shape, Station},
    terrain::{Terrain, TunnelBudget, TunnelKey},
};
use bevy::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

#[derive(Default)]
pub(super) struct ObservationTunnels {
    base: Option<BaseTunnels>,
    occupied: Vec<OccupiedTunnel>,
}

struct BaseTunnels {
    terrain: Terrain,
    network: Network,
    positions: HashMap<Entity, Vec2>,
    keys: HashSet<TunnelKey>,
}

struct OccupiedTunnel {
    key: TunnelKey,
    points: Vec<Vec2>,
    crosses: bool,
}

fn point_bits(point: Vec2) -> [u32; 2] {
    [point.x.to_bits(), point.y.to_bits()]
}

fn same_points(first: &[Vec2], second: &[Vec2]) -> bool {
    first.len() == second.len()
        && first
            .iter()
            .copied()
            .map(point_bits)
            .eq(second.iter().copied().map(point_bits))
}

fn same_terrain(first: &Terrain, second: &Terrain) -> bool {
    match (&first.river, &second.river) {
        (None, None) => true,
        (Some(first), Some(second)) => {
            same_points(&first.centers, &second.centers)
                && first.half_width.to_bits() == second.half_width.to_bits()
                && first.widths.len() == second.widths.len()
                && first
                    .widths
                    .iter()
                    .map(|value| value.to_bits())
                    .eq(second.widths.iter().map(|value| value.to_bits()))
                && first.ribbon.len() == second.ribbon.len()
                && first
                    .ribbon
                    .iter()
                    .flatten()
                    .copied()
                    .map(point_bits)
                    .eq(second.ribbon.iter().flatten().copied().map(point_bits))
                && first.islands.len() == second.islands.len()
                && first
                    .islands
                    .iter()
                    .zip(&second.islands)
                    .all(|(first, second)| same_points(&first.outline, &second.outline))
        }
        _ => false,
    }
}

impl BaseTunnels {
    fn matches(
        &self,
        terrain: &Terrain,
        network: &Network,
        positions: &HashMap<Entity, Vec2>,
    ) -> bool {
        self.network.lines == network.lines
            && self.network.unlocked == network.unlocked
            && self.positions.len() == positions.len()
            && self.positions.iter().all(|(entity, point)| {
                positions
                    .get(entity)
                    .is_some_and(|other| point_bits(*point) == point_bits(*other))
            })
            && same_terrain(&self.terrain, terrain)
    }
}

impl ObservationTunnels {
    fn used(
        &mut self,
        terrain: &Terrain,
        network: &Network,
        positions: &HashMap<Entity, Vec2>,
        occupied: &[(usize, Entity, Entity, crate::game::geometry::TrackPath)],
    ) -> usize {
        if self
            .base
            .as_ref()
            .is_none_or(|base| !base.matches(terrain, network, positions))
        {
            self.base = Some(BaseTunnels {
                terrain: terrain.clone(),
                network: network.clone(),
                positions: positions.clone(),
                keys: crate::game::terrain::allocations(terrain, network, None, positions, &[])
                    .into_keys()
                    .collect(),
            });
            self.occupied.clear();
        }
        // Allocation deduplicates by line and undirected endpoints. An occupied
        // rail cannot add a tunnel when the current route already consumes it.
        let mut keys = self.base.as_ref().unwrap().keys.clone();
        let mut next = Vec::new();
        for (line, from, to, path) in occupied {
            let key = TunnelKey::new(*line, *from, *to);
            if keys.contains(&key) {
                continue;
            }
            let crosses = self
                .occupied
                .iter()
                .find(|entry| entry.key == key && same_points(&entry.points, path.points()))
                .map_or_else(|| terrain.needs_tunnel(path), |entry| entry.crosses);
            next.push(OccupiedTunnel {
                key,
                points: path.points().to_vec(),
                crosses,
            });
            if crosses {
                keys.insert(key);
            }
        }
        // Retain only current occupied paths; removed trains cannot grow this cache.
        self.occupied = next;
        keys.len()
    }
}

fn used_tunnels(world: &mut World, cache: &mut ObservationTunnels) -> usize {
    let positions = world
        .query::<(Entity, &Station)>()
        .iter(world)
        .map(|(entity, station)| (entity, station.position))
        .collect();
    let occupied = world
        .query::<(&Train, &RailLeg)>()
        .iter(world)
        .map(|(train, leg)| (train.line, leg.from, leg.to, leg.path.clone()))
        .collect::<Vec<_>>();
    cache.used(
        world.resource::<Terrain>(),
        world.resource::<Network>(),
        &positions,
        &occupied,
    )
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PublicStation {
    pub id: u64,
    pub x: f32,
    pub y: f32,
    pub shape: Shape,
    /// Destinations of visible passenger glyphs in FIFO order, after layout and clipping.
    pub queue: Vec<Shape>,
    /// Number of visible glyphs. The current observer sets this to `queue.len()`.
    #[serde(default)]
    pub queue_visible_count: usize,
    /// Rendered ring fraction, quantized to 1/64. Full rings hide the grace window.
    pub pressure: f32,
    pub interchange: bool,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PublicLine {
    pub index: usize,
    pub stops: Vec<u64>,
    pub closed: bool,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PublicTrain {
    #[serde(default)]
    pub shinkansen: bool,
    pub id: u64,
    pub line: usize,
    pub x: f32,
    pub y: f32,
    /// Heading in 1/256-turn increments in (-π, π], with west represented by +π.
    pub angle: f32,
    pub carriages: usize,
    /// Visible destination glyphs, six per locomotive/carriage, as in the renderer.
    pub passengers: Vec<Vec<Shape>>,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PublicStock {
    #[serde(default)]
    pub shinkansens: usize,
    pub locomotives: usize,
    pub carriages: usize,
    pub tunnels: usize,
    pub interchanges: usize,
    pub unlocked_lines: usize,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PublicObservation {
    pub schema_version: u32,
    pub rules_version: u32,
    pub tick: u64,
    pub elapsed_seconds: f32,
    pub score: u64,
    pub terminal: bool,
    pub upgrade_offers: Vec<String>,
    pub stations: Vec<PublicStation>,
    pub lines: Vec<PublicLine>,
    pub trains: Vec<PublicTrain>,
    pub stock: PublicStock,
    /// Visible city/mode selection, also determining public map geometry and rules.
    #[serde(default)]
    pub map: CityMap,
    #[serde(default)]
    pub mode: GameMode,
    pub revision: u64,
}

impl PublicObservation {
    /// Can the same public layout have produced both observations? Queue, pose
    /// and score may advance while the policy decides. A camera zoom can also
    /// round a stationary point onto a different world-space pixel grid.
    pub fn structure_compatible(&self, next: &Self) -> bool {
        if self.schema_version != next.schema_version
            || self.rules_version != next.rules_version
            || self.map != next.map
            || self.mode != next.mode
            || self.terminal != next.terminal
            || self.upgrade_offers != next.upgrade_offers
            || self.lines != next.lines
            || self.stock != next.stock
            || self.stations.len() != next.stations.len()
            || !self
                .trains
                .iter()
                .map(train_structure)
                .eq(next.trains.iter().map(train_structure))
        {
            return false;
        }

        // The public clock rounds to 0.1 seconds. Use the upper pixel size in
        // each observation's time interval; the normal camera zoom is monotone.
        let times = [
            f64::from(self.elapsed_seconds),
            f64::from(next.elapsed_seconds),
        ];
        let scale = |t| view_scale(self.map, self.mode, t);
        let first_scale = scale(times[0].min(times[1]) - 0.05);
        let last_scale = scale(times[0].max(times[1]) + 0.05);
        let moving_grid = first_scale != last_scale && self.tick != next.tick;
        let tolerance = (scale(times[0] + 0.05) + scale(times[1] + 0.05)) * 0.5;
        let compatible = |a: f32, b: f32| {
            a == b
                || (moving_grid && (a - b).abs() <= tolerance + f32::EPSILON * a.abs().max(b.abs()))
        };
        self.stations.iter().zip(&next.stations).all(|(a, b)| {
            a.id == b.id
                && a.shape == b.shape
                && a.interchange == b.interchange
                && compatible(a.x, b.x)
                && compatible(a.y, b.y)
        })
    }
}

fn train_structure(train: &PublicTrain) -> (u64, usize, usize, bool) {
    (train.id, train.line, train.carriages, train.shinkansen)
}

fn quantize(value: f32, unit: f32) -> f32 {
    (value / unit).round() * unit
}
fn quantize_heading(angle: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    let heading = quantize(angle, TAU / 256.);
    if heading == -PI { PI } else { heading }
}
#[derive(Resource, Debug, Clone, Copy)]
pub struct PublicViewport {
    /// Queue layout follows the logical window, independently of world-space clipping.
    pub mobile: bool,
    pub width: f32,
    pub height: f32,
}
impl Default for PublicViewport {
    fn default() -> Self {
        Self {
            mobile: false,
            width: 1280.,
            height: 800.,
        }
    }
}
pub(super) fn canonical_view_size(map: CityMap) -> Vec2 {
    crate::game::expansion::projection_size(Vec2::new(1280., 800.), map)
}

pub(super) fn view_scale(map: CityMap, mode: GameMode, elapsed: f64) -> f32 {
    if mode == GameMode::Creative {
        1.
    } else {
        crate::game::expansion::city_scale_for(elapsed, map)
    }
}

fn in_view(point: Vec2, scale: f32, viewport: PublicViewport) -> bool {
    let screen = point / scale;
    screen.x.abs() <= viewport.width * 0.5 && screen.y.abs() <= viewport.height * 0.5
}
/// Canonical 1280x800 window with the city's AutoMin projection: positions are
/// rounded to logical projection pixels and angles
/// to 1/256 turn. This is a semantic sensor, not pixel recognition. It clips to
/// the viewport and conservatively censors vehicle glyphs behind stations.
/// Subpixel reveal animation and arbitrary glyph/glyph overlap are not modeled.
/// No random phase, pending event, passenger age or train control flag is read.
pub fn observe_world(world: &mut World, tick: u64) -> PublicObservation {
    observe_world_cached(world, tick, &mut ObservationTunnels::default())
}

/// Keep the memo outside the World so observing cannot consume an ECS entity ID.
pub(super) fn observe_world_cached(
    world: &mut World,
    tick: u64,
    tunnels: &mut ObservationTunnels,
) -> PublicObservation {
    sync_object_ids(world);
    let map = world.resource::<MapSelection>().active;
    let mode = world.resource::<ModeSelection>().active;
    let elapsed = world.resource::<GameClock>().elapsed;
    let viewport = world
        .get_resource::<PublicViewport>()
        .copied()
        .unwrap_or_else(|| {
            let size = canonical_view_size(map);
            PublicViewport {
                mobile: false,
                width: size.x,
                height: size.y,
            }
        });
    let state = *world.resource::<State<GameState>>().get();
    let scale = view_scale(map, mode, elapsed);
    let mut stations = world
        .query::<(
            &ObjectId,
            &Station,
            &StationQueue,
            &Overcrowding,
            Has<Interchange>,
        )>()
        .iter(world)
        .filter(|(_, station, _, _, _)| in_view(station.position, scale, viewport))
        .map(|(id, station, queue, pressure, interchange)| {
            let visible = queue
                .passengers
                .iter()
                .take(queue_visible_limit(
                    queue.capacity,
                    map.rules().station_capacity,
                    viewport.mobile,
                ))
                .enumerate()
                .filter_map(|(index, p)| {
                    let point = station.position
                        + queue_glyph_position_for(
                            index,
                            interchange,
                            queue.capacity,
                            viewport.mobile,
                        );
                    in_view(point, scale, viewport).then_some(p.destination)
                })
                .collect::<Vec<_>>();
            PublicStation {
                id: id.0,
                x: quantize(station.position.x, scale),
                y: quantize(station.position.y, scale),
                shape: station.shape,
                queue_visible_count: visible.len(),
                queue: visible,
                pressure: quantize(pressure.fraction(), 1. / 64.).clamp(0., 1.),
                interchange,
            }
        })
        .collect::<Vec<_>>();
    stations.sort_by_key(|s| s.id);
    let known = world
        .query::<(Entity, &ObjectId)>()
        .iter(world)
        .map(|(entity, id)| (entity, id.0))
        .collect::<std::collections::HashMap<_, _>>();
    let network = world.resource::<Network>();
    let lines = network
        .lines
        .iter()
        .enumerate()
        .take(network.unlocked)
        .map(|(index, line)| PublicLine {
            index,
            stops: line
                .stops
                .iter()
                .filter_map(|id| known.get(id).copied())
                .collect(),
            closed: line.closed,
        })
        .collect();
    // Station icons and pressure sectors are drawn above passenger glyphs in
    // vehicles. Mask their enclosing disks conservatively; never recover cargo
    // hidden behind a station from the Onboard component.
    let train_occluders = stations
        .iter()
        .map(|station| {
            (
                Vec2::new(station.x, station.y),
                if station.pressure > 0. {
                    if station.interchange { 31. } else { 19. }
                } else if station.interchange {
                    19.
                } else {
                    crate::game::stations::STATION_RADIUS + 1.
                },
            )
        })
        .collect::<Vec<_>>();
    let mut trains = world
        .query::<(
            &ObjectId,
            &Train,
            &Transform,
            &RollingStock,
            &Onboard,
            &TrainTrail,
            &crate::game::motion::TrainMotion,
        )>()
        .iter(world)
        .filter(|(_, _, pose, _, _, _, _)| in_view(pose.translation.truncate(), scale, viewport))
        .map(|(id, train, pose, stock, onboard, trail, motion)| {
            let angle = pose.rotation.to_euler(EulerRot::XYZ).2;
            PublicTrain {
                shinkansen: motion.shinkansen == Some(true),
                id: id.0,
                line: train.line,
                x: quantize(pose.translation.x, scale),
                y: quantize(pose.translation.y, scale),
                angle: quantize_heading(angle),
                carriages: stock.carriages,
                passengers: (0..=stock.carriages)
                    .map(|unit| {
                        let (position, rotation) = trail.pose(
                            unit as f32 * crate::game::fleet::CARRIAGE_SPACING,
                            pose.translation.truncate(),
                            angle,
                        );
                        onboard
                            .unit_passengers(unit)
                            .take(6)
                            .enumerate()
                            .filter_map(|(slot, p)| {
                                let local = Vec2::new(
                                    -7. + (slot % 3) as f32 * 7.,
                                    if slot < 3 { 3.2 } else { -3.2 },
                                );
                                let glyph_position =
                                    position + local.rotate(Vec2::from_angle(rotation));
                                (in_view(glyph_position, scale, viewport)
                                    && !train_occluders.iter().any(|(center, radius)| {
                                        glyph_position.distance(*center) <= radius + 2.
                                    }))
                                .then_some(p.destination)
                            })
                            .collect()
                    })
                    .collect(),
            }
        })
        .collect::<Vec<_>>();
    trains.sort_by_key(|t| t.id);
    let used_trains = world.query::<&Train>().iter(world).count();
    let used_carriages = world
        .query::<&RollingStock>()
        .iter(world)
        .map(|s| s.carriages)
        .sum::<usize>();
    let installed = world.query::<&Interchange>().iter(world).count();
    let used_tunnels = used_tunnels(world, tunnels);
    let used_shinkansens = world
        .query::<&crate::game::motion::TrainMotion>()
        .iter(world)
        .filter(|m| m.shinkansen == Some(true))
        .count();
    let fleet = world.resource::<Fleet>();
    let held = world.resource::<crate::game::fleet::StockReservations>();
    let mut observation = PublicObservation {
        schema_version: 2,
        rules_version: crate::game::RULES_VERSION,
        tick,
        elapsed_seconds: ((elapsed / 0.1).round() * 0.1) as f32,
        score: world.resource::<PassengerStats>().delivered,
        terminal: state == GameState::GameOver,
        upgrade_offers: if state == GameState::Upgrade {
            world
                .resource::<WeeklyProgress>()
                .visible_offers()
                .map(|offers| offers.into_iter().map(|o| format!("{o:?}")).collect())
                .unwrap_or_default()
        } else {
            Vec::new()
        },
        stations,
        lines,
        trains,
        stock: PublicStock {
            shinkansens: fleet.shinkansens.saturating_sub(used_shinkansens),
            locomotives: fleet
                .locomotives
                .saturating_sub(used_trains + held.locomotives),
            carriages: fleet
                .carriages
                .saturating_sub(used_carriages + held.carriages),
            tunnels: world
                .resource::<TunnelBudget>()
                .total
                .saturating_sub(used_tunnels),
            interchanges: world
                .resource::<InterchangeStock>()
                .total
                .saturating_sub(installed),
            unlocked_lines: world.resource::<Network>().unlocked,
        },
        map,
        mode,
        revision: 0,
    };
    // A revision of visible data only: changing hidden RNG/latents cannot affect it.
    let structural = serde_json::json!({
        "stations": observation.stations.iter().map(|s| (s.id,s.shape,s.interchange,s.x,s.y)).collect::<Vec<_>>(),
        "lines": observation.lines,
        "trains": observation.trains.iter().map(|t| (t.id,t.line,t.carriages)).collect::<Vec<_>>(),
        "stock": observation.stock, "offers": observation.upgrade_offers,
        "map": observation.map, "mode": observation.mode, "terminal": observation.terminal,
    });
    let bytes = serde_json::to_vec(&structural).expect("finite public projection");
    observation.revision = bytes.into_iter().fold(0xcbf29ce484222325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    });
    observation
}

#[cfg(test)]
mod tunnel_cache_tests {
    use super::*;
    use crate::game::{geometry::TrackPath, islands::Island, terrain::River};

    fn flat_river() -> Terrain {
        Terrain {
            river: Some(River {
                centers: vec![Vec2::new(-1000., 0.), Vec2::new(1000., 0.)],
                ..default()
            }),
        }
    }

    fn check(
        cache: &mut ObservationTunnels,
        terrain: &Terrain,
        network: &Network,
        positions: &HashMap<Entity, Vec2>,
        occupied: &[(usize, Entity, Entity, TrackPath)],
    ) -> usize {
        let expected =
            crate::game::terrain::allocations(terrain, network, None, positions, occupied).len();
        assert_eq!(cache.used(terrain, network, positions, occupied), expected);
        expected
    }

    #[test]
    fn public_tunnel_cache_tracks_direct_geometry_changes_without_a_tick() {
        let (a, b) = (Entity::from_bits(1), Entity::from_bits(2));
        let mut positions =
            HashMap::from([(a, Vec2::new(-100., -80.)), (b, Vec2::new(100., -80.))]);
        let mut network = Network::default();
        network.lines[0].stops = vec![a, b];
        let mut terrain = flat_river();
        let mut cache = ObservationTunnels::default();
        assert_eq!(check(&mut cache, &terrain, &network, &positions, &[]), 0);
        positions.get_mut(&b).unwrap().y = 80.;
        assert_eq!(check(&mut cache, &terrain, &network, &positions, &[]), 1);
        network.lines[0].stops.clear();
        assert_eq!(check(&mut cache, &terrain, &network, &positions, &[]), 0);
        network.lines[0].stops = vec![a, b];
        assert_eq!(check(&mut cache, &terrain, &network, &positions, &[]), 1);
        positions.get_mut(&b).unwrap().y = -80.;
        terrain.river.as_mut().unwrap().widths = vec![100., 100.];
        assert_eq!(check(&mut cache, &terrain, &network, &positions, &[]), 1);
        terrain.river.as_mut().unwrap().widths.clear();
        assert_eq!(check(&mut cache, &terrain, &network, &positions, &[]), 0);
        terrain.river.as_mut().unwrap().half_width = 100.;
        assert_eq!(check(&mut cache, &terrain, &network, &positions, &[]), 1);
        terrain.river.as_mut().unwrap().half_width = 15.;
        for point in &mut terrain.river.as_mut().unwrap().centers {
            point.y = -80.;
        }
        assert_eq!(check(&mut cache, &terrain, &network, &positions, &[]), 1);
        terrain.river.as_mut().unwrap().islands.push(Island {
            outline: vec![
                Vec2::new(-200., -100.),
                Vec2::new(200., -100.),
                Vec2::new(200., -60.),
                Vec2::new(-200., -60.),
            ],
        });
        assert_eq!(check(&mut cache, &terrain, &network, &positions, &[]), 0);
        terrain.river.as_mut().unwrap().islands.clear();
        terrain.river.as_mut().unwrap().ribbon = vec![
            [Vec2::new(-1000., 200.), Vec2::new(-1000., 240.)],
            [Vec2::new(1000., 200.), Vec2::new(1000., 240.)],
        ];
        assert_eq!(check(&mut cache, &terrain, &network, &positions, &[]), 0);
        terrain.river = None;
        assert_eq!(check(&mut cache, &terrain, &network, &positions, &[]), 0);
    }

    #[test]
    fn public_tunnel_cache_merges_current_routes_and_occupied_old_paths() {
        let (a, b) = (Entity::from_bits(1), Entity::from_bits(2));
        let positions = HashMap::from([(a, Vec2::new(-100., -80.)), (b, Vec2::new(100., -80.))]);
        let mut network = Network::default();
        network.lines[0].stops = vec![a, b];
        let terrain = flat_river();
        let mut cache = ObservationTunnels::default();
        let wet = TrackPath::from_points(vec![positions[&a], Vec2::new(0., 80.), positions[&b]]);
        let dry = TrackPath::between(positions[&a], positions[&b]);
        let mut occupied = vec![(0, a, b, wet.clone())];
        assert_eq!(
            check(&mut cache, &terrain, &network, &positions, &occupied),
            1
        );
        occupied.push((0, a, b, dry.clone()));
        assert_eq!(
            check(&mut cache, &terrain, &network, &positions, &occupied),
            1
        );
        occupied.reverse();
        assert_eq!(
            check(&mut cache, &terrain, &network, &positions, &occupied),
            1
        );
        occupied.push((1, a, b, wet));
        assert_eq!(
            check(&mut cache, &terrain, &network, &positions, &occupied),
            2
        );
        occupied = vec![(0, a, b, dry)];
        assert_eq!(
            check(&mut cache, &terrain, &network, &positions, &occupied),
            0
        );
        assert_eq!(check(&mut cache, &terrain, &network, &positions, &[]), 0);
    }
}

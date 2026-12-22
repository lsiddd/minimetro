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
    terrain::{Terrain, TunnelAllocationCache, TunnelBudget},
};
use bevy::prelude::*;
use serde::{Deserialize, Serialize};

type StationData = (
    &'static ObjectId,
    &'static Station,
    &'static StationQueue,
    &'static Overcrowding,
    Has<Interchange>,
);
type TrainData = (
    &'static ObjectId,
    &'static Train,
    &'static Transform,
    &'static RollingStock,
    &'static Onboard,
    &'static TrainTrail,
    &'static crate::game::motion::TrainMotion,
);

pub(super) struct ObservationCache {
    pub(super) vehicles: super::operations::Vehicles,
    stations: QueryState<StationData>,
    trains: QueryState<TrainData>,
    positions: QueryState<(Entity, &'static Station)>,
    occupied: QueryState<(&'static Train, &'static RailLeg)>,
    locomotives: QueryState<(), With<Train>>,
    carriages: QueryState<&'static RollingStock>,
    interchanges: QueryState<(), With<Interchange>>,
    motion: QueryState<&'static crate::game::motion::TrainMotion>,
    tunnels: TunnelAllocationCache,
    revision_bytes: Vec<u8>,
}
impl ObservationCache {
    pub(super) fn new(world: &mut World) -> Self {
        Self {
            vehicles: world.query(),
            stations: world.query(),
            trains: world.query(),
            positions: world.query(),
            occupied: world.query(),
            locomotives: world.query_filtered(),
            carriages: world.query(),
            interchanges: world.query_filtered(),
            motion: world.query(),
            tunnels: TunnelAllocationCache::default(),
            revision_bytes: Vec::new(),
        }
    }

    pub(super) fn used_tunnels(&mut self, world: &World) -> usize {
        let positions = self
            .positions
            .iter(world)
            .map(|(entity, station)| (entity, station.position))
            .collect();
        let occupied = self
            .occupied
            .iter(world)
            .map(|(train, leg)| (train.line, leg.from, leg.to, leg.path.clone()))
            .collect::<Vec<_>>();
        self.tunnels.used(
            world.resource::<Terrain>(),
            world.resource::<Network>(),
            &positions,
            &occupied,
        )
    }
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub room: Option<bool>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service: Option<super::operations::TrainService>,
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

pub(super) fn in_view(point: Vec2, scale: f32, viewport: PublicViewport) -> bool {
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
    let mut cache = ObservationCache::new(world);
    observe_world_cached(world, tick, &mut cache, None)
}

/// Keep the memo outside the World so observing cannot consume an ECS entity ID.
pub(super) fn observe_world_cached(
    world: &mut World,
    tick: u64,
    cache: &mut ObservationCache,
    published_tunnels: Option<usize>,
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
    let mut stations = cache
        .stations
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
    let network = world.resource::<Network>();
    let lines = network
        .lines
        .iter()
        .enumerate()
        .take(network.unlocked)
        .map(|(index, line)| PublicLine {
            index,
            room: None,
            stops: line
                .stops
                .iter()
                .filter_map(|id| world.get::<ObjectId>(*id).map(|id| id.0))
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
    let mut trains = cache
        .trains
        .iter(world)
        .filter(|(_, _, pose, _, _, _, _)| in_view(pose.translation.truncate(), scale, viewport))
        .map(|(id, train, pose, stock, onboard, trail, motion)| {
            let angle = pose.rotation.to_euler(EulerRot::XYZ).2;
            PublicTrain {
                service: None,
                shinkansen: motion.shinkansen == Some(true),
                id: id.0,
                line: train.line,
                x: quantize(pose.translation.x, scale),
                y: quantize(pose.translation.y, scale),
                angle: quantize_heading(angle),
                carriages: stock.carriages,
                passengers: (0..=stock.carriages)
                    .map(|unit| {
                        let mut riders = onboard.unit_passengers(unit).take(6).peekable();
                        if riders.peek().is_none() {
                            return Vec::new();
                        }
                        let (position, rotation) = trail.pose(
                            unit as f32 * crate::game::fleet::CARRIAGE_SPACING,
                            pose.translation.truncate(),
                            angle,
                        );
                        let heading = Vec2::from_angle(rotation);
                        riders
                            .enumerate()
                            .filter_map(|(slot, p)| {
                                let local = Vec2::new(
                                    -7. + (slot % 3) as f32 * 7.,
                                    if slot < 3 { 3.2 } else { -3.2 },
                                );
                                let glyph_position = position + local.rotate(heading);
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
    let used_trains = cache.locomotives.iter(world).count();
    let used_carriages = cache
        .carriages
        .iter(world)
        .map(|s| s.carriages)
        .sum::<usize>();
    let installed = cache.interchanges.iter(world).count();
    let used_tunnels = published_tunnels.unwrap_or_else(|| cache.used_tunnels(world));
    let used_shinkansens = cache
        .motion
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
    observation.revision = layout_revision(&observation, &mut cache.revision_bytes);
    observation
}

fn layout_revision(observation: &PublicObservation, bytes: &mut Vec<u8>) -> u64 {
    // Keep the sorted key order and f32 -> f64 promotion of the original
    // serde_json::Value representation. The revision is part of saved replays.
    #[derive(Serialize)]
    struct Line<'a> {
        closed: bool,
        index: usize,
        #[serde(skip_serializing_if = "Option::is_none")]
        room: Option<bool>,
        stops: &'a [u64],
    }
    #[derive(Serialize)]
    #[serde(remote = "PublicStock")]
    struct Stock {
        carriages: usize,
        interchanges: usize,
        locomotives: usize,
        shinkansens: usize,
        tunnels: usize,
        unlocked_lines: usize,
    }
    #[derive(Serialize)]
    struct Layout<'a> {
        lines: Vec<Line<'a>>,
        map: CityMap,
        mode: GameMode,
        offers: &'a [String],
        stations: Vec<(u64, Shape, bool, f64, f64)>,
        #[serde(with = "Stock")]
        stock: &'a PublicStock,
        terminal: bool,
        trains: Vec<(u64, usize, usize)>,
    }

    let layout = Layout {
        lines: observation
            .lines
            .iter()
            .map(|line| Line {
                closed: line.closed,
                index: line.index,
                room: line.room,
                stops: &line.stops,
            })
            .collect(),
        map: observation.map,
        mode: observation.mode,
        offers: &observation.upgrade_offers,
        stations: observation
            .stations
            .iter()
            .map(|s| (s.id, s.shape, s.interchange, f64::from(s.x), f64::from(s.y)))
            .collect(),
        stock: &observation.stock,
        terminal: observation.terminal,
        trains: observation
            .trains
            .iter()
            .map(|t| (t.id, t.line, t.carriages))
            .collect(),
    };
    bytes.clear();
    serde_json::to_writer(&mut *bytes, &layout).expect("finite public projection");
    bytes.iter().fold(0xcbf29ce484222325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::application::agent::Simulator;
    use crate::game::commands::{ActionPlan, GameCommand};

    #[test]
    fn layout_revision_matches_saved_observation_format() {
        let mut simulator = Simulator::new(42);
        let stops = simulator.observe().stations.iter().map(|s| s.id).collect();
        simulator.apply_plan(&ActionPlan {
            actions: vec![GameCommand::SetLine {
                line: 0,
                stops,
                closed: false,
            }],
        });
        let mut observation = simulator.advance_ticks(1337).observation;
        simulator.add_controls(&mut observation);
        observation.upgrade_offers.push("Carriage".into());
        observation.terminal = true;
        let original = serde_json::json!({
            "stations": observation.stations.iter().map(|s| (s.id,s.shape,s.interchange,s.x,s.y)).collect::<Vec<_>>(),
            "lines": observation.lines,
            "trains": observation.trains.iter().map(|t| (t.id,t.line,t.carriages)).collect::<Vec<_>>(),
            "stock": observation.stock, "offers": observation.upgrade_offers,
            "map": observation.map, "mode": observation.mode, "terminal": observation.terminal,
        });
        let expected = serde_json::to_vec(&original)
            .unwrap()
            .into_iter()
            .fold(0xcbf29ce484222325u64, |h, b| {
                (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
            });
        assert_eq!(layout_revision(&observation, &mut Vec::new()), expected);
    }
}

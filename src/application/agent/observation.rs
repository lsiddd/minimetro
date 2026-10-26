//! Semantic projection of visible glyphs and HUD values, without hidden dynamics.
use crate::application::passenger_view::{QUEUE_GLYPH_LIMIT, queue_glyph_position, queue_overflow};
use crate::game::{
    commands::{ObjectId, sync_object_ids},
    fleet::{Fleet, RollingStock, TrainTrail},
    interchanges::{Interchange, InterchangeStock},
    maps::{CityMap, MapSelection},
    modes::{GameMode, ModeSelection},
    network::Network,
    passengers::{Onboard, PassengerStats, StationQueue},
    progression::WeeklyProgress,
    simulation::Train,
    state::{GameClock, GameState, Overcrowding},
    stations::{Shape, Station},
    terrain::{Terrain, TunnelBudget},
};
use bevy::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PublicStation {
    pub id: u64,
    pub x: f32,
    pub y: f32,
    pub shape: Shape,
    /// Visible FIFO prefix, then visible overflow destination counts expanded in
    /// Shape::ALL order. Counted riders retain their destinations, never their
    /// hidden FIFO order; the wire format remains compatible with schema 1.
    pub queue: Vec<Shape>,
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
fn quantize(value: f32, unit: f32) -> f32 {
    (value / unit).round() * unit
}
#[derive(Resource, Debug, Clone, Copy)]
pub struct PublicViewport {
    pub width: f32,
    pub height: f32,
}
impl Default for PublicViewport {
    fn default() -> Self {
        Self {
            width: 1280.,
            height: 800.,
        }
    }
}
fn in_view(point: Vec2, scale: f32, viewport: PublicViewport) -> bool {
    let screen = point / scale;
    screen.x.abs() <= viewport.width * 0.5 && screen.y.abs() <= viewport.height * 0.5
}
/// Fixed 1280x800 logical view: positions are rounded to screen pixels and angles
/// to 1/256 turn. This is a semantic sensor, not pixel recognition. It clips to
/// the viewport and conservatively censors vehicle glyphs behind stations.
/// Subpixel reveal animation and arbitrary glyph/glyph overlap are not modeled.
/// No random phase, pending event, passenger age or train control flag is read.
pub fn observe_world(world: &mut World, tick: u64) -> PublicObservation {
    sync_object_ids(world);
    let map = world.resource::<MapSelection>().active;
    let mode = world.resource::<ModeSelection>().active;
    let elapsed = world.resource::<GameClock>().elapsed;
    let viewport = world
        .get_resource::<PublicViewport>()
        .copied()
        .unwrap_or_default();
    let state = *world.resource::<State<GameState>>().get();
    let scale = if mode == GameMode::Creative {
        1.
    } else {
        crate::game::expansion::city_scale_for(elapsed, map)
    };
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
        .map(
            |(id, station, queue, pressure, interchange)| PublicStation {
                id: id.0,
                x: quantize(station.position.x, scale),
                y: quantize(station.position.y, scale),
                shape: station.shape,
                queue: queue
                    .passengers
                    .iter()
                    .take(QUEUE_GLYPH_LIMIT)
                    .enumerate()
                    .filter_map(|(index, p)| {
                        let point = station.position + queue_glyph_position(index, interchange);
                        in_view(point, scale, viewport).then_some(p.destination)
                    })
                    .chain(
                        queue_overflow(queue, interchange)
                            .into_iter()
                            .filter(|count| {
                                let glyph = station.position + count.position;
                                // Only sense a count when both its symbol and its entire
                                // decimal label fit in the visible viewport.
                                let label_end = glyph
                                    + Vec2::new(
                                        12. + count.count.to_string().len() as f32 * 8.,
                                        0.,
                                    );
                                in_view(glyph, scale, viewport)
                                    && in_view(label_end, scale, viewport)
                            })
                            .flat_map(|count| std::iter::repeat_n(count.destination, count.count)),
                    )
                    .collect(),
                pressure: quantize(pressure.fraction(), 1. / 64.).clamp(0., 1.),
                interchange,
            },
        )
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
                    if station.interchange { 42. } else { 30. }
                } else if station.interchange {
                    27.
                } else {
                    18.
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
                angle: quantize(angle, std::f32::consts::TAU / 256.),
                carriages: stock.carriages,
                passengers: (0..=stock.carriages)
                    .map(|unit| {
                        let (position, rotation) = trail.pose(
                            unit as f32 * crate::game::fleet::CARRIAGE_SPACING,
                            pose.translation.truncate(),
                            angle,
                        );
                        onboard
                            .passengers
                            .iter()
                            .skip(unit * 6)
                            .take(6)
                            .enumerate()
                            .filter_map(|(slot, p)| {
                                let local = Vec2::new(
                                    -7. + (slot % 3) as f32 * 5.,
                                    if slot < 3 { 2.3 } else { -2.3 },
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
    let positions = world
        .query::<(Entity, &Station)>()
        .iter(world)
        .map(|(id, s)| (id, s.position))
        .collect();
    let occupied = world
        .query::<(&Train, &crate::game::simulation::RailLeg)>()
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
    let used_shinkansens = world
        .query::<&crate::game::motion::TrainMotion>()
        .iter(world)
        .filter(|m| m.shinkansen == Some(true))
        .count();
    let fleet = world.resource::<Fleet>();
    let held = world.resource::<crate::game::fleet::StockReservations>();
    let mut observation = PublicObservation {
        schema_version: 1,
        tick,
        elapsed_seconds: ((elapsed / 0.1).round() * 0.1) as f32,
        score: world.resource::<PassengerStats>().delivered,
        terminal: state == GameState::GameOver,
        upgrade_offers: if state == GameState::Upgrade {
            world
                .resource::<WeeklyProgress>()
                .offers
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
        "stations": observation.stations.iter().map(|s| (s.id,s.shape,s.interchange)).collect::<Vec<_>>(),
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

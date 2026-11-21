//! Vehicle hit testing, stock drags and reversible placement previews.
use crate::{
    application::session::{SessionAction, SessionActionsSet},
    game::{
        fleet::{FleetCommand, FleetUsage, RollingStock, TrainTrail},
        network::Network,
        simulation::{RetiringTrain, Train},
        state::GameState,
        stations::Station,
        transfers::{PendingTransfer, RailPlacement, VehicleCommand},
    },
    presentation::interaction::UiButton,
};
use bevy::{ecs::system::SystemParam, prelude::*};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VehicleSource {
    StockLocomotive,
    StockCarriage,
    Locomotive(Entity),
    Carriage { train: Entity, index: usize },
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VehicleTarget {
    Rail(RailPlacement),
    Train(Entity),
    Stock,
}
#[derive(Debug, Clone, Copy)]
pub struct VehicleDrag {
    pub source: VehicleSource,
    pub start: Vec2,
    pub position: Vec2,
    pub target: Option<VehicleTarget>,
    pub moved: bool,
}
#[derive(Resource, Default, Debug)]
pub struct VehicleDragState {
    pub drag: Option<VehicleDrag>,
    pub consumed: bool,
}
impl VehicleDragState {
    pub fn reserved_locomotive(&self) -> usize {
        usize::from(
            self.drag
                .is_some_and(|d| d.source == VehicleSource::StockLocomotive),
        )
    }
    pub fn reserved_carriage(&self) -> usize {
        usize::from(
            self.drag
                .is_some_and(|d| d.source == VehicleSource::StockCarriage),
        )
    }
}
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VehicleInputSet;
pub struct VehicleInputPlugin;
impl Plugin for VehicleInputPlugin {
    fn build(&self, app: &mut App) {
        app.add_message::<crate::application::audio::InteractionCue>()
            .init_resource::<VehicleDragState>()
            .add_systems(
                Update,
                (drag_vehicles, sync_reservations)
                    .chain()
                    .in_set(VehicleInputSet)
                    .after(SessionActionsSet)
                    .before(crate::presentation::input::MapInputSet),
            );
    }
}
type VehicleViews<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static Train,
        &'static RollingStock,
        &'static TrainTrail,
        &'static Transform,
        Option<&'static PendingTransfer>,
        Option<&'static RetiringTrain>,
    ),
>;
#[derive(SystemParam)]
struct Scene<'w, 's> {
    window: Single<'w, 's, &'static Window>,
    camera: Single<
        'w,
        's,
        (&'static Camera, &'static GlobalTransform),
        With<crate::presentation::scene::MapCamera>,
    >,
    buttons: Query<'w, 's, (&'static UiButton, &'static GlobalTransform)>,
    tooltips: Query<
        'w,
        's,
        (
            &'static crate::presentation::interaction::UiHover,
            &'static GlobalTransform,
        ),
    >,
    vehicles: VehicleViews<'w, 's>,
    stations: Query<
        'w,
        's,
        (
            Entity,
            &'static Station,
            Option<&'static crate::game::interchanges::Interchange>,
        ),
    >,
    network: Res<'w, Network>,
    usage: Res<'w, FleetUsage>,
    state: crate::game::state::CommandState<'w>,
    weekly: Res<'w, crate::game::progression::WeeklyProgress>,
    pointer: Res<'w, crate::presentation::input::PointerState>,
    result: Res<'w, crate::game::state::GameResult>,
    mode: Res<'w, crate::game::modes::ModeSelection>,
    maps: Res<'w, crate::game::maps::MapSelection>,
    editor: Res<'w, crate::game::creative::CreativeEditor>,
}
fn stock_button(scene: &Scene, p: Vec2) -> Option<SessionAction> {
    scene
        .buttons
        .iter()
        .find(|(b, t)| {
            matches!(
                b.action,
                SessionAction::DeployTrain | SessionAction::AttachCarriage
            ) && b.contains_minimum(
                t,
                p,
                crate::presentation::input::world_units_per_pixel(scene.camera.0, scene.camera.1),
            )
        })
        .map(|(b, _)| b.action)
}
fn rail(scene: &Scene, p: Vec2, reverse: bool) -> Option<RailPlacement> {
    let mut best: Option<(RailPlacement, f32, bool)> = None;
    for (index, line) in scene
        .network
        .lines
        .iter()
        .enumerate()
        .take(scene.network.unlocked)
    {
        let mut stops = line.stops.clone();
        if line.closed
            && let Some(first) = stops.first().copied()
        {
            stops.push(first);
        }
        for pair in stops.windows(2) {
            let Some(path) =
                crate::game::tracks::path_for(&scene.network, index, pair[0], pair[1], |entity| {
                    scene
                        .stations
                        .get(entity)
                        .ok()
                        .map(|(_, station, _)| station.position)
                })
            else {
                continue;
            };
            let (distance, error) = path.project(p);
            let selected = index == scene.network.selected;
            if error <= 20.0
                && best.is_none_or(|(_, previous, was_selected)| {
                    error < previous - 0.25
                        || ((error - previous).abs() <= 0.25 && selected && !was_selected)
                })
            {
                best = Some((
                    RailPlacement {
                        line: index,
                        from: if reverse { pair[1] } else { pair[0] },
                        to: if reverse { pair[0] } else { pair[1] },
                        distance: if reverse {
                            path.length() - distance
                        } else {
                            distance
                        },
                    },
                    error,
                    selected,
                ));
            }
        }
    }
    best.map(|(target, _, _)| target)
}
fn pick_vehicle(scene: &Scene, p: Vec2) -> Option<VehicleSource> {
    if scene.mode.active == crate::game::modes::GameMode::Extreme {
        return None;
    }
    let (camera, global) = *scene.camera;
    let units = crate::presentation::input::world_units_per_pixel(camera, global);
    if scene.stations.iter().any(|(_, s, i)| {
        p.distance(s.position) < crate::presentation::input::station_hit_radius(i.is_some(), units)
    }) || crate::game::terminals::at_with_tolerance(
        &scene.network,
        p,
        |e| {
            scene
                .stations
                .get(e)
                .ok()
                .map(|(_, station, _)| station.position)
        },
        13_f32.max(22. * units),
    )
    .is_some()
    {
        return None;
    }
    let mut best = None;
    let mut error = f32::INFINITY;
    let minimum = units * 22.;
    for (entity, _, stock, trail, transform, pending, retiring) in &scene.vehicles {
        if pending.is_some() || retiring.is_some() {
            continue;
        }
        let angle = transform.rotation.to_euler(EulerRot::XYZ).2;
        for index in 0..=stock.carriages {
            let (center, angle) = trail.pose(
                index as f32 * crate::game::fleet::CARRIAGE_SPACING,
                transform.translation.truncate(),
                angle,
            );
            let local = (p - center).rotate(Vec2::from_angle(-angle));
            if local.x.abs() <= 16_f32.max(minimum)
                && local.y.abs() <= 10_f32.max(minimum)
                && p.distance_squared(center) < error
            {
                error = p.distance_squared(center);
                best = Some(if index == 0 {
                    VehicleSource::Locomotive(entity)
                } else {
                    VehicleSource::Carriage {
                        train: entity,
                        index,
                    }
                });
            }
        }
    }
    best
}
fn carriage_target(scene: &Scene, p: Vec2, source: VehicleSource) -> Option<Entity> {
    let line = rail(scene, p, false).map(|rail| rail.line);
    let mut best: Option<(Entity, bool, f32)> = None;
    for (entity, train, stock, trail, transform, pending, retiring) in &scene.vehicles {
        if pending.is_some()
            || retiring.is_some()
            || matches!(source, VehicleSource::Carriage { train, .. } if train == entity)
            || train.line >= scene.network.unlocked
            || scene.network.lines[train.line].stops.len() < 2
        {
            continue;
        }
        let angle = transform.rotation.to_euler(EulerRot::XYZ).2;
        let mut body = None;
        for index in 0..=stock.carriages {
            let (center, angle) = trail.pose(
                index as f32 * crate::game::fleet::CARRIAGE_SPACING,
                transform.translation.truncate(),
                angle,
            );
            let local = (p - center).rotate(Vec2::from_angle(-angle));
            if local.x.abs() <= 16. && local.y.abs() <= 10. {
                let distance = p.distance_squared(center);
                body = Some(body.map_or(distance, |previous: f32| previous.min(distance)));
            }
        }
        let direct = body.is_some();
        if !direct && line != Some(train.line) {
            continue;
        }
        let distance = body.unwrap_or_else(|| p.distance_squared(transform.translation.truncate()));
        if best.is_none_or(|(_, previous_direct, previous)| {
            (direct && !previous_direct) || (direct == previous_direct && distance < previous)
        }) {
            best = Some((entity, direct, distance));
        }
    }
    best.map(|(entity, _, _)| entity)
}

fn drag_vehicles(
    scene: Scene,
    mouse: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    mut state: ResMut<VehicleDragState>,
    mut requests: MessageWriter<VehicleCommand>,
    mut clicks: MessageWriter<FleetCommand>,
    mut cues: MessageWriter<crate::application::audio::InteractionCue>,
) {
    state.consumed = false;
    let allowed = matches!(scene.state.get(), GameState::Playing | GameState::Paused)
        && scene.weekly.offers.is_none()
        && scene.result.station.is_none()
        && !(scene.mode.active == crate::game::modes::GameMode::Creative
            && scene.editor.tool != crate::game::creative::EditorTool::Routes);
    let position = scene.window.cursor_position().and_then(|p| {
        let (c, g) = *scene.camera;
        c.viewport_to_world_2d(g, p).ok()
    });
    if !allowed
        || !scene.window.focused
        || keys.just_pressed(KeyCode::Escape)
        || mouse.just_pressed(MouseButton::Right)
    {
        state.consumed = state.drag.take().is_some();
        if state.consumed {
            cues.write(crate::application::audio::InteractionCue(
                crate::application::audio::AudioCue::Cancel,
            ));
        }
        return;
    }
    if position.is_none() {
        state.consumed = state.drag.take().is_some();
        if state.consumed {
            cues.write(crate::application::audio::InteractionCue(
                crate::application::audio::AudioCue::Cancel,
            ));
        }
        return;
    }
    if scene.pointer.tool != crate::presentation::input::MapTool::Routes
        && state.drag.is_none()
        && position.is_none_or(|p| stock_button(&scene, p).is_none())
    {
        return;
    }
    if mouse.just_pressed(MouseButton::Left)
        && let Some(p) = position
    {
        let stock = stock_button(&scene, p);
        if stock.is_none()
            && (scene.buttons.iter().any(|(button, transform)| {
                button.contains_minimum(
                    transform,
                    p,
                    crate::presentation::input::world_units_per_pixel(
                        scene.camera.0,
                        scene.camera.1,
                    ),
                )
            }) || scene
                .tooltips
                .iter()
                .any(|(tooltip, transform)| tooltip.contains(transform, p)))
        {
            state.consumed = true;
            return;
        }
        let source = match stock {
            Some(SessionAction::DeployTrain) if scene.usage.locomotives_free > 0 => {
                Some(VehicleSource::StockLocomotive)
            }
            Some(SessionAction::AttachCarriage) if scene.usage.carriages_free > 0 => {
                Some(VehicleSource::StockCarriage)
            }
            Some(_) => {
                state.consumed = true;
                None
            }
            _ => pick_vehicle(&scene, p),
        };
        if let Some(source) = source {
            state.drag = Some(VehicleDrag {
                source,
                start: p,
                position: p,
                target: None,
                moved: false,
            });
        }
    }
    let Some(mut drag) = state.drag else {
        return;
    };
    state.consumed = true;
    if let Some(p) = position {
        drag.position = p;
        drag.moved |= p.distance(drag.start)
            > 6. * crate::presentation::input::world_units_per_pixel(
                scene.camera.0,
                scene.camera.1,
            );
    }
    drag.target = if stock_button(&scene, drag.position).is_some()
        && matches!(
            drag.source,
            VehicleSource::Locomotive(_) | VehicleSource::Carriage { .. }
        ) {
        Some(VehicleTarget::Stock)
    } else {
        match drag.source {
            VehicleSource::StockLocomotive | VehicleSource::Locomotive(_) => {
                let source = if let VehicleSource::Locomotive(entity) = drag.source {
                    scene
                        .vehicles
                        .get(entity)
                        .ok()
                        .map(|(_, train, _, _, _, _, _)| train.line)
                } else {
                    None
                };
                let load = crate::game::allocation::LineLoad::collect(
                    scene
                        .vehicles
                        .iter()
                        .map(|(entity, train, _, _, _, pending, _)| {
                            (entity, train.line, pending.copied())
                        }),
                    None,
                );
                rail(
                    &scene,
                    drag.position,
                    keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight),
                )
                .filter(|target| {
                    load.allows_for_city(target.line, source, scene.mode.active, scene.maps.active)
                })
                .map(VehicleTarget::Rail)
            }
            _ => carriage_target(&scene, drag.position, drag.source).map(VehicleTarget::Train),
        }
    };
    if mouse.just_released(MouseButton::Left) {
        cues.write(crate::application::audio::InteractionCue(
            if !drag.moved || drag.target.is_some() {
                crate::application::audio::AudioCue::Allocate
            } else {
                crate::application::audio::AudioCue::Cancel
            },
        ));
        if !drag.moved {
            match drag.source {
                VehicleSource::StockLocomotive => {
                    clicks.write(FleetCommand::Deploy(scene.network.selected));
                }
                VehicleSource::StockCarriage => {
                    clicks.write(FleetCommand::Attach(scene.network.selected));
                }
                _ => {}
            }
        } else {
            match (drag.source, drag.target) {
                (VehicleSource::StockLocomotive, Some(VehicleTarget::Rail(target))) => {
                    requests.write(VehicleCommand::Deploy(target));
                }
                (VehicleSource::StockCarriage, Some(VehicleTarget::Train(target))) => {
                    requests.write(VehicleCommand::Attach(target));
                }
                (VehicleSource::Locomotive(source), Some(VehicleTarget::Rail(target))) => {
                    requests.write(VehicleCommand::MoveLocomotive {
                        source,
                        target: Some(target),
                    });
                }
                (VehicleSource::Locomotive(source), Some(VehicleTarget::Stock)) => {
                    requests.write(VehicleCommand::MoveLocomotive {
                        source,
                        target: None,
                    });
                }
                (VehicleSource::Carriage { train, index }, Some(VehicleTarget::Train(target))) => {
                    requests.write(VehicleCommand::MoveCarriage {
                        source: train,
                        index,
                        target: Some(target),
                    });
                }
                (VehicleSource::Carriage { train, index }, Some(VehicleTarget::Stock)) => {
                    requests.write(VehicleCommand::MoveCarriage {
                        source: train,
                        index,
                        target: None,
                    });
                }
                _ => {}
            }
        }
        state.drag = None;
    } else {
        state.drag = Some(drag);
    }
}

fn sync_reservations(
    drag: Res<VehicleDragState>,
    mut reservations: ResMut<crate::game::fleet::StockReservations>,
) {
    let updated = crate::game::fleet::StockReservations {
        locomotives: drag.reserved_locomotive(),
        carriages: drag.reserved_carriage(),
    };
    if *reservations != updated {
        *reservations = updated;
    }
}

//! Mesh-based vector presentation, kept separate from game entities.
#[path = "creative_rendering.rs"]
mod creative_rendering;
#[path = "direction_rendering.rs"]
mod direction_rendering;
#[path = "passenger_rendering.rs"]
mod passenger_rendering;
#[path = "pressure_rendering.rs"]
mod pressure_rendering;
#[path = "vehicle_rendering.rs"]
mod vehicle_rendering;
use crate::interchanges::Interchange;
use bevy::{camera::ScalingMode, prelude::*};
use std::collections::HashMap;

use crate::{
    config,
    fleet::{RollingStock, TrainTrail},
    geometry::TrackPath,
    input::{PointerState, palette_position},
    network::Network,
    simulation::{RailLeg, Train},
    stations::{STATION_RADIUS, Shape, Station},
};

#[derive(Component)]
pub struct MapCamera;
#[derive(Component)]
struct StationVisual;
#[derive(Component)]
struct StationIcon;
#[derive(Component)]
struct TrainPaint {
    line: usize,
}
#[derive(Component)]
struct RouteVisual;
#[derive(Component)]
struct PaletteVisual;
#[derive(Component)]
pub(super) struct TrainUnit {
    pub train: Entity,
    pub index: usize,
}
#[derive(Resource)]
struct VectorAssets {
    circle: Handle<Mesh>,
    connection_ring: Handle<Mesh>,
    direction: Handle<Mesh>,
    shapes: HashMap<Shape, Handle<Mesh>>,
    outlines: HashMap<Shape, Handle<Mesh>>,
    square: Handle<Mesh>,
    stroke: Handle<ColorMaterial>,
    background: Handle<ColorMaterial>,
    pressure: Handle<ColorMaterial>,
    invalid: Handle<ColorMaterial>,
    editor_preview: Handle<ColorMaterial>,
    editor_invalid: Handle<ColorMaterial>,
    lines: [Handle<ColorMaterial>; 7],
}

pub struct RenderingPlugin;
impl Plugin for RenderingPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<crate::palette::LineMaterials>()
            .init_resource::<crate::view::MapView>()
            .insert_resource(ClearColor(config::BACKGROUND))
            .add_systems(Startup, (setup_camera, setup_assets))
            .add_plugins(vehicle_rendering::VehicleRenderingPlugin)
            .add_systems(
                PostUpdate,
                (
                    draw_stations,
                    draw_routes,
                    draw_palette,
                    direction_rendering::draw_directions,
                    creative_rendering::preview,
                    (
                        draw_trains,
                        passenger_rendering::draw_passengers,
                        passenger_rendering::impatience.run_if(crate::state::simulation_running),
                    )
                        .chain(),
                    pressure_rendering::add_rings,
                )
                    .before(bevy::transform::TransformSystems::Propagate),
            )
            .add_systems(
                Update,
                (
                    (
                        pressure_rendering::animate_pressure,
                        pressure_rendering::reveal_stations,
                    )
                        .run_if(crate::photo::visuals_running),
                    passenger_rendering::reveal,
                    update_train_units,
                ),
            );
    }
}

fn setup_camera(mut commands: Commands) {
    commands.spawn((
        Camera2d,
        MapCamera,
        bevy::camera::visibility::RenderLayers::layer(0).with(1),
        Msaa::Sample4,
        Projection::Orthographic(OrthographicProjection {
            scaling_mode: ScalingMode::AutoMin {
                min_width: 1000.0,
                min_height: 800.0,
            },
            ..OrthographicProjection::default_2d()
        }),
    ));
}

fn setup_assets(
    mut commands: Commands,
    mut line_materials: ResMut<crate::palette::LineMaterials>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
) {
    commands.insert_resource(VectorAssets {
        connection_ring: meshes.add(crate::shapes::stroked(Shape::Circle, 22., 2.5)),
        circle: meshes.add(Circle::new(1.0)),
        direction: meshes.add(Triangle2d::new(
            Vec2::new(-5., -4.),
            Vec2::new(5., 0.),
            Vec2::new(-5., 4.),
        )),
        shapes: Shape::ALL
            .into_iter()
            .map(|s| (s, meshes.add(crate::shapes::filled(s))))
            .collect(),
        outlines: Shape::ALL
            .into_iter()
            .map(|s| {
                (
                    s,
                    meshes.add(crate::shapes::stroked(s, STATION_RADIUS - 1.5, 3.0)),
                )
            })
            .collect(),
        square: meshes.add(Rectangle::new(2.0, 2.0)),
        stroke: materials.add(Color::srgb(0.19, 0.21, 0.23)),
        background: materials.add(config::BACKGROUND),
        pressure: materials.add(Color::srgba(0.19, 0.21, 0.23, 0.7)),
        invalid: materials.add(Color::srgb(0.65, 0.65, 0.63)),
        editor_preview: materials.add(Color::srgba(0.19, 0.21, 0.23, 0.3)),
        editor_invalid: materials.add(Color::srgba(0.88, 0.24, 0.22, 0.3)),
        lines: crate::palette::materials(&mut materials, &mut line_materials, 1.),
    });
}

type StationPresentations<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        Ref<'static, Station>,
        Option<Ref<'static, Interchange>>,
        Option<&'static StationVisual>,
    ),
>;
fn draw_stations(
    mut commands: Commands,
    assets: Res<VectorAssets>,
    stations: StationPresentations,
    old: Query<(Entity, &ChildOf), With<StationIcon>>,
) {
    for (entity, station, facility, visual) in &stations {
        if visual.is_none() {
            commands.entity(entity).insert((
                StationVisual,
                pressure_rendering::StationReveal::default(),
                Transform::from_translation(station.position.extend(5.0))
                    .with_scale(Vec3::new(0.001, 0.001, 1.0)),
                Visibility::default(),
            ));
        } else if !station.is_changed() && !facility.as_ref().is_some_and(|i| i.is_added()) {
            continue;
        }
        for (e, parent) in &old {
            if parent.parent() == entity {
                commands.entity(e).despawn();
            }
        }
        let factor = if facility.is_some() { 1.5 } else { 1.0 };
        commands.entity(entity).with_children(|parent| {
            parent.spawn((
                StationIcon,
                Mesh2d(assets.shapes[&station.shape].clone()),
                MeshMaterial2d(assets.background.clone()),
                Transform::from_xyz(0.0, 0.0, 0.1).with_scale(Vec3::new(
                    (STATION_RADIUS - 1.5) * factor,
                    (STATION_RADIUS - 1.5) * factor,
                    1.0,
                )),
            ));
            parent.spawn((
                StationIcon,
                Mesh2d(assets.outlines[&station.shape].clone()),
                MeshMaterial2d(assets.stroke.clone()),
                Transform::from_xyz(0.0, 0.0, 0.2).with_scale(Vec3::new(factor, factor, 1.0)),
            ));
        });
    }
}

fn dot(
    commands: &mut Commands,
    assets: &VectorAssets,
    p: Vec2,
    radius: f32,
    material: &Handle<ColorMaterial>,
    z: f32,
) {
    commands.spawn((
        RouteVisual,
        bevy::camera::visibility::RenderLayers::layer(1),
        Mesh2d(assets.circle.clone()),
        MeshMaterial2d(material.clone()),
        Transform::from_translation(p.extend(z)).with_scale(Vec3::new(radius, radius, 1.0)),
    ));
}

fn segment(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    path: &TrackPath,
    material: &Handle<ColorMaterial>,
) {
    commands.spawn((
        RouteVisual,
        Mesh2d(meshes.add(crate::rail_mesh::stroke(path, false))),
        MeshMaterial2d(material.clone()),
        Transform::from_xyz(0., 0., 1.),
    ));
}
fn dashed_segment(
    commands: &mut Commands,
    assets: &VectorAssets,
    meshes: &mut Assets<Mesh>,
    path: &TrackPath,
) {
    if path.length < 0.001 {
        return;
    }
    commands.spawn((
        RouteVisual,
        Mesh2d(meshes.add(crate::rail_mesh::stroke(path, true))),
        MeshMaterial2d(assets.invalid.clone()),
        Transform::from_xyz(0., 0., 2.5),
    ));
}

fn draw_palette(
    mut commands: Commands,
    assets: Res<VectorAssets>,
    network: Res<Network>,
    view: Res<crate::view::MapView>,
    state: Res<State<crate::state::GameState>>,
    old: Query<Entity, With<PaletteVisual>>,
) {
    if !network.is_changed() && !view.is_changed() && !state.is_changed() && !old.is_empty() {
        return;
    }
    for entity in &old {
        commands.entity(entity).despawn();
    }
    if *state.get() == crate::state::GameState::Photo {
        return;
    }
    for i in 0..network.unlocked {
        let p = palette_position(i, network.unlocked) * view.scale;
        let layers = if i == network.selected {
            vec![
                (22., &assets.stroke, 6.),
                (19., &assets.background, 6.1),
                (14., &assets.lines[i], 6.2),
            ]
        } else {
            vec![(14., &assets.lines[i], 6.2)]
        };
        for (radius, material, depth) in layers {
            commands.spawn((
                PaletteVisual,
                bevy::camera::visibility::RenderLayers::layer(1),
                Mesh2d(assets.circle.clone()),
                MeshMaterial2d(material.clone()),
                Transform::from_translation(p.extend(depth)).with_scale(Vec3::new(
                    radius * view.scale,
                    radius * view.scale,
                    1.,
                )),
            ));
        }
    }
}

fn terminal_bar(
    commands: &mut Commands,
    assets: &VectorAssets,
    tip: Vec2,
    across: Vec2,
    material: &Handle<ColorMaterial>,
) {
    commands.spawn((
        RouteVisual,
        Mesh2d(assets.square.clone()),
        MeshMaterial2d(material.clone()),
        Transform::from_translation(tip.extend(1.))
            .with_rotation(Quat::from_rotation_z(across.y.atan2(across.x)))
            .with_scale(Vec3::new(crate::terminals::HALF_BAR, 3.5, 1.)),
    ));
}
fn draw_routes(
    mut commands: Commands,
    assets: (
        Res<VectorAssets>,
        ResMut<Assets<Mesh>>,
        Query<Ref<Interchange>>,
    ),
    network: Option<Res<Network>>,
    pointer: Option<Res<PointerState>>,
    stations: Query<(Entity, Ref<Station>)>,
    previous: Query<Entity, With<RouteVisual>>,
    legs: Query<(&Train, Ref<RailLeg>)>,
) {
    let (assets, mut meshes, facilities) = assets;
    let (Some(network), Some(pointer)) = (network, pointer) else {
        return;
    };
    if !network.is_changed()
        && !pointer.is_changed()
        && !stations.iter().any(|(_, station)| station.is_changed())
        && !facilities.iter().any(|facility| facility.is_added())
        && !legs.iter().any(|(_, leg)| leg.is_changed())
    {
        return;
    }
    for e in &previous {
        commands.entity(e).despawn();
    }
    let mut display = (*network).clone();
    if let Some(draft) = pointer.draft.as_ref().filter(|_| pointer.error.is_none()) {
        display.lines[draft.line] = draft.route.clone();
    }
    for (index, route) in display.lines.iter().enumerate() {
        let mut stops = route.stops.clone();
        if route.closed
            && let Some(first) = stops.first().copied()
        {
            stops.push(first);
        }
        for pair in stops.windows(2) {
            if pointer.draft.as_ref().is_some_and(|draft| {
                draft.line == index
                    && pointer.error.is_none()
                    && pointer.position.is_some()
                    && draft.insertion_gap() == Some((pair[0], pair[1]))
            }) {
                continue;
            }
            if let Some(path) =
                crate::tracks::path_for(&display, index, pair[0], pair[1], |entity| {
                    stations
                        .get(entity)
                        .ok()
                        .map(|(_, station)| station.position)
                })
            {
                let skipped = stations
                    .iter()
                    .filter(|(entity, _)| *entity != pair[0] && *entity != pair[1])
                    .map(|(_, station)| station.position)
                    .collect::<Vec<_>>();
                commands.spawn((
                    RouteVisual,
                    Mesh2d(meshes.add(crate::bypass::stroke(&path, &skipped))),
                    MeshMaterial2d(assets.lines[index].clone()),
                    Transform::from_xyz(0., 0., 1.),
                ));
            }
        }
    }
    let dragging_end = pointer.draft.as_ref().filter(|draft| {
        !draft.route.closed
            && draft.insertion_gap().is_none()
            && pointer.position.is_some()
            && pointer.hovered.is_none()
    });
    for terminal in crate::terminals::handles(&display, |entity| {
        stations
            .get(entity)
            .ok()
            .map(|(_, station)| station.position)
    }) {
        if dragging_end.is_some_and(|draft| {
            draft.line == terminal.line && draft.endpoint() == terminal.station
        }) {
            continue;
        }
        segment(
            &mut commands,
            &mut meshes,
            &TrackPath::between(terminal.center, terminal.tip),
            &assets.lines[terminal.line],
        );
        terminal_bar(
            &mut commands,
            &assets,
            terminal.tip,
            terminal.across,
            &assets.lines[terminal.line],
        );
    }
    // Retain the occupied track until a train finishes its leg after an edit.
    for (train, leg) in &legs {
        let draft = pointer
            .draft
            .as_ref()
            .filter(|draft| draft.line == train.line && pointer.error.is_none());
        let line = &display.lines[train.line];
        let bending_occupied = draft
            .and_then(|draft| draft.insertion_gap())
            .is_some_and(|(a, b)| (a == leg.from && b == leg.to) || (a == leg.to && b == leg.from));
        let current = crate::tracks::path_for(&display, train.line, leg.from, leg.to, |entity| {
            stations
                .get(entity)
                .ok()
                .map(|(_, station)| station.position)
        });
        let changed = current.is_none_or(|path| path.points != leg.path.points);
        if !crate::tracks::connects(line, leg.from, leg.to) || bending_occupied || changed {
            segment(
                &mut commands,
                &mut meshes,
                &leg.path,
                &assets.lines[train.line],
            );
        }
    }
    if pointer.error.is_some()
        && let Some(draft) = &pointer.draft
    {
        let mut stops = draft.route.stops.clone();
        if draft.route.closed
            && let Some(first) = stops.first().copied()
        {
            stops.push(first);
        }
        let mut candidate = (*network).clone();
        candidate.lines[draft.line] = draft.route.clone();
        for pair in stops.windows(2) {
            if let Some(path) =
                crate::tracks::path_for(&candidate, draft.line, pair[0], pair[1], |entity| {
                    stations
                        .get(entity)
                        .ok()
                        .map(|(_, station)| station.position)
                })
            {
                dashed_segment(&mut commands, &assets, &mut meshes, &path);
            }
        }
    }
    if let (Some(draft), Some(p)) = (&pointer.draft, pointer.position) {
        let positions = if let Some((from, to)) = draft.insertion_gap() {
            match (stations.get(from), stations.get(to)) {
                (Ok((_, a)), Ok((_, b))) => vec![(a.position, p), (p, b.position)],
                _ => Vec::new(),
            }
        } else if !draft.route.closed {
            stations
                .get(draft.endpoint())
                .map(|(_, station)| vec![(station.position, p)])
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        for (a, b) in positions {
            let path = TrackPath::between(a, b);
            if dragging_end.is_some()
                && let Some((tip, across)) = crate::terminals::preview(&path)
            {
                let material = if pointer.error.is_some() {
                    &assets.invalid
                } else {
                    &assets.lines[draft.line]
                };
                terminal_bar(&mut commands, &assets, tip, across, material);
            }
            if pointer.error.is_some() {
                dashed_segment(&mut commands, &assets, &mut meshes, &path);
            } else {
                segment(&mut commands, &mut meshes, &path, &assets.lines[draft.line]);
            }
        }
    }
    let highlighted = pointer
        .draft
        .as_ref()
        .map(|draft| draft.line)
        .or_else(|| pointer.highlight_line.then_some(network.selected));
    if let Some(index) = highlighted {
        for entity in &display.lines[index].stops {
            if let Ok((_, station)) = stations.get(*entity) {
                commands.spawn((
                    RouteVisual,
                    bevy::camera::visibility::RenderLayers::layer(1),
                    Mesh2d(assets.connection_ring.clone()),
                    MeshMaterial2d(assets.lines[index].clone()),
                    Transform::from_translation(station.position.extend(2.8)).with_scale(
                        Vec3::splat(if facilities.contains(*entity) {
                            1.5
                        } else {
                            1.
                        }),
                    ),
                ));
            }
        }
    }
    if let Some(e) = pointer.hovered
        && let Ok((_, s)) = stations.get(e)
    {
        dot(
            &mut commands,
            &assets,
            s.position,
            if pointer.tool == crate::input::MapTool::Interchange {
                33.0
            } else {
                21.0
            },
            if pointer.tool == crate::input::MapTool::Interchange {
                &assets.lines[3]
            } else {
                &assets.lines[network.selected]
            },
            3.0,
        );
        dot(
            &mut commands,
            &assets,
            s.position,
            if pointer.tool == crate::input::MapTool::Interchange {
                30.0
            } else {
                18.0
            },
            &assets.background,
            3.1,
        );
    }
}

type PaintedTrains<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static Train,
        Ref<'static, RollingStock>,
        &'static TrainTrail,
        &'static Transform,
        Option<&'static TrainPaint>,
    ),
>;
fn draw_trains(
    mut commands: Commands,
    assets: Res<VectorAssets>,
    trains: PaintedTrains,
    old: Query<(Entity, &TrainUnit)>,
) {
    for (entity, train, stock, trail, transform, paint) in &trains {
        if !stock.is_changed() && paint.is_some_and(|p| p.line == train.line) {
            continue;
        }
        commands
            .entity(entity)
            .insert(TrainPaint { line: train.line });
        for (unit_entity, unit) in &old {
            if unit.train == entity {
                commands.entity(unit_entity).despawn();
            }
        }
        let angle = transform.rotation.to_euler(EulerRot::XYZ).2;
        commands.entity(entity).with_children(|parent| {
            for index in 0..=stock.carriages {
                let (p, a) = trail.pose(
                    index as f32 * crate::fleet::CARRIAGE_SPACING,
                    transform.translation.truncate(),
                    angle,
                );
                let local = (p - transform.translation.truncate()).rotate(Vec2::from_angle(-angle));
                parent
                    .spawn((
                        TrainUnit {
                            train: entity,
                            index,
                        },
                        Transform::from_translation(local.extend(0.0))
                            .with_rotation(Quat::from_rotation_z(a - angle)),
                        Visibility::default(),
                    ))
                    .with_children(|p| {
                        p.spawn((
                            Mesh2d(assets.square.clone()),
                            MeshMaterial2d(assets.stroke.clone()),
                            Transform::from_scale(Vec3::new(13.0, 6.5, 1.0)),
                        ));
                        p.spawn((
                            Mesh2d(assets.square.clone()),
                            MeshMaterial2d(assets.lines[train.line].clone()),
                            Transform::from_xyz(0.0, 0.0, 0.1)
                                .with_scale(Vec3::new(11.0, 4.5, 1.0)),
                        ));
                        if index == 0 {
                            p.spawn((
                                Mesh2d(assets.square.clone()),
                                MeshMaterial2d(assets.background.clone()),
                                Transform::from_xyz(9.0, 0.0, 0.2)
                                    .with_scale(Vec3::new(1.2, 3.0, 1.0)),
                            ));
                        }
                    });
            }
        });
    }
}
fn update_train_units(
    trains: Query<(&TrainTrail, &Transform), With<Train>>,
    mut units: Query<(&TrainUnit, &mut Transform), Without<Train>>,
) {
    for (unit, mut transform) in &mut units {
        let Ok((trail, parent)) = trains.get(unit.train) else {
            continue;
        };
        let angle = parent.rotation.to_euler(EulerRot::XYZ).2;
        let (p, a) = trail.pose(
            unit.index as f32 * crate::fleet::CARRIAGE_SPACING,
            parent.translation.truncate(),
            angle,
        );
        let local = (p - parent.translation.truncate()).rotate(Vec2::from_angle(-angle));
        transform.translation = local.extend(0.0);
        transform.rotation = Quat::from_rotation_z(a - angle);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn startup_creates_exactly_one_map_camera() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .add_systems(Startup, setup_camera);
        app.update();
        let world = app.world_mut();
        let mut cameras = world.query_filtered::<&Camera2d, With<MapCamera>>();
        assert_eq!(cameras.iter(world).count(), 1);
    }
}

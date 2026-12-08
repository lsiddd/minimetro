//! Mesh-based vector presentation, kept separate from game entities.
use crate::{
    game::{
        fleet::{RollingStock, TrainTrail},
        interchanges::Interchange,
        network::Network,
        simulation::Train,
        stations::{STATION_RADIUS, Shape, Station},
    },
    presentation::{config, scene::MapCamera},
};
mod creative_rendering;
mod direction_rendering;
mod passenger_rendering;
mod pressure_rendering;
mod route_rendering;
mod vehicle_rendering;
use crate::presentation::appearance::{ThemeMaterials, ThemeRole};
use bevy::{camera::ScalingMode, prelude::*};
use std::collections::HashMap;

#[derive(Component)]
struct StationVisual;
#[derive(Component)]
struct StationIcon;
#[derive(Component)]
struct TrainPaint {
    retired: bool,
    shinkansen: bool,
    line: usize,
}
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
    hover_ring: Handle<Mesh>,
    interchange_hover_ring: Handle<Mesh>,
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
    onboard: [Handle<ColorMaterial>; 7],
    retired_lines: [Handle<ColorMaterial>; 7],
}

pub struct RenderingPlugin;
impl Plugin for RenderingPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(PreUpdate, attach_train_visibility);
        route_rendering::register(app);
        app.init_resource::<crate::presentation::palette::LineMaterials>()
            .init_resource::<crate::presentation::view::MapView>()
            .init_resource::<ThemeMaterials>()
            .init_resource::<crate::presentation::layout::HudLayout>()
            .insert_resource(ClearColor(config::BACKGROUND))
            .add_systems(Startup, (setup_camera, setup_assets))
            .add_plugins(vehicle_rendering::VehicleRenderingPlugin)
            .add_systems(
                PostUpdate,
                (
                    draw_stations,
                    draw_palette,
                    direction_rendering::draw_directions,
                    creative_rendering::preview,
                    (
                        draw_trains,
                        passenger_rendering::draw_passengers,
                        passenger_rendering::impatience
                            .run_if(crate::game::state::simulation_running),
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
                        .run_if(crate::presentation::photo::visuals_running),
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
    mut line_materials: ResMut<crate::presentation::palette::LineMaterials>,
    mut theme: ResMut<ThemeMaterials>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
) {
    commands.insert_resource(VectorAssets {
        hover_ring: meshes.add(Annulus::new(18., 21.)),
        interchange_hover_ring: meshes.add(Annulus::new(30., 33.)),
        connection_ring: meshes.add(crate::presentation::shapes::stroked(
            Shape::Circle,
            22.,
            2.5,
        )),
        circle: meshes.add(Circle::new(1.0)),
        direction: meshes.add(Triangle2d::new(
            Vec2::new(-5., -4.),
            Vec2::new(5., 0.),
            Vec2::new(-5., 4.),
        )),
        shapes: Shape::ALL
            .into_iter()
            .map(|s| (s, meshes.add(crate::presentation::shapes::filled(s))))
            .collect(),
        outlines: Shape::ALL
            .into_iter()
            .map(|s| {
                (
                    s,
                    meshes.add(crate::presentation::shapes::stroked(
                        s,
                        STATION_RADIUS - 1.575,
                        3.15,
                    )),
                )
            })
            .collect(),
        square: meshes.add(Rectangle::new(2.0, 2.0)),
        stroke: theme.add(&mut materials, ThemeRole::Ink, 1.),
        background: theme.add(&mut materials, ThemeRole::StationInterior, 1.),
        pressure: theme.add(&mut materials, ThemeRole::Ink, 0.7),
        invalid: theme.add(&mut materials, ThemeRole::Muted, 1.),
        editor_preview: theme.add(&mut materials, ThemeRole::Ink, 0.3),
        editor_invalid: theme.add(&mut materials, ThemeRole::Warning, 0.3),
        lines: crate::presentation::palette::materials(&mut materials, &mut line_materials, 1.),
        retired_lines: crate::presentation::palette::retired_materials(
            &mut materials,
            &mut line_materials,
        ),
        onboard: crate::presentation::palette::occupancy_materials(
            &mut materials,
            &mut line_materials,
        ),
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
                    (STATION_RADIUS - 1.575) * factor,
                    (STATION_RADIUS - 1.575) * factor,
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

fn draw_palette(
    mut commands: Commands,
    assets: Res<VectorAssets>,
    network: Res<Network>,
    view: Res<crate::presentation::view::MapView>,
    state: Res<State<crate::game::state::GameState>>,
    old: Query<Entity, With<PaletteVisual>>,
    layout: Res<crate::presentation::layout::HudLayout>,
) {
    if !network.is_changed() && !view.is_changed() && !state.is_changed() && !old.is_empty() {
        return;
    }
    for entity in &old {
        commands.entity(entity).despawn();
    }
    if *state.get() == crate::game::state::GameState::Photo {
        return;
    }
    for i in 0..network.unlocked {
        let p =
            layout.palette(i, network.unlocked) * (view.scale * layout.pixel_scale) + view.center;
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
                    radius * view.scale * layout.pixel_scale,
                    radius * view.scale * layout.pixel_scale,
                    1.,
                )),
            ));
        }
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
        Option<&'static crate::game::simulation::RailLeg>,
        &'static crate::game::motion::TrainMotion,
    ),
>;
fn draw_trains(
    mut commands: Commands,
    assets: Res<VectorAssets>,
    trains: PaintedTrains,
    network: Option<Res<Network>>,
    old: Query<(Entity, &TrainUnit)>,
) {
    for (entity, train, stock, trail, transform, paint, leg, motion) in &trains {
        let retired = leg
            .zip(network.as_deref())
            .is_some_and(|(leg, net)| !train.serves_leg(net, leg));
        if !stock.is_changed()
            && paint.is_some_and(|p| {
                p.retired == retired
                    && p.line == train.line
                    && p.shinkansen == (motion.shinkansen == Some(true))
            })
        {
            continue;
        }
        commands.entity(entity).insert((
            TrainPaint {
                retired,
                line: train.line,
                shinkansen: motion.shinkansen == Some(true),
            },
            Visibility::default(),
        ));
        for (unit_entity, unit) in &old {
            if unit.train == entity {
                commands.entity(unit_entity).despawn();
            }
        }
        let body_material = if retired {
            &assets.retired_lines[train.line]
        } else {
            &assets.lines[train.line]
        };
        let angle = transform.rotation.to_euler(EulerRot::XYZ).2;
        commands.entity(entity).with_children(|parent| {
            for index in 0..=stock.carriages {
                let (p, a) = trail.pose(
                    index as f32 * crate::game::fleet::CARRIAGE_SPACING,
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
                            MeshMaterial2d(body_material.clone()),
                            Transform::from_xyz(0.0, 0.0, 0.1)
                                .with_scale(Vec3::new(11.9, 6.65, 1.0)),
                        ));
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
            unit.index as f32 * crate::game::fleet::CARRIAGE_SPACING,
            parent.translation.truncate(),
            angle,
        );
        let local = (p - parent.translation.truncate()).rotate(Vec2::from_angle(-angle));
        transform.translation = local.extend(0.0);
        transform.rotation = Quat::from_rotation_z(a - angle);
    }
}

fn attach_train_visibility(
    mut commands: Commands,
    trains: Query<Entity, (With<crate::game::simulation::Train>, Without<Visibility>)>,
) {
    for train in &trains {
        commands.entity(train).insert(Visibility::default());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn startup_creates_exactly_one_map_camera() {
        let mut app = App::new();
        app.add_plugins(crate::test_support::minimal_plugins())
            .add_systems(Startup, setup_camera);
        app.update();
        let world = app.world_mut();
        let mut cameras = world.query_filtered::<&Camera2d, With<MapCamera>>();
        assert_eq!(cameras.iter(world).count(), 1);
    }
}

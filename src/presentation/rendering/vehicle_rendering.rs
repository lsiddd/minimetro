//! Translucent stock preview and a snap marker during vehicle drags.
use crate::{
    game::{
        network::Network,
        simulation::Train,
        stations::{Shape, Station},
        transfers::RailPlacement,
    },
    presentation::vehicle_input::{VehicleDragState, VehicleTarget},
};
use bevy::prelude::*;
#[derive(Resource)]
struct PreviewAssets {
    colors: [Handle<ColorMaterial>; 7],
    invalid: Handle<ColorMaterial>,
}
#[derive(Component)]
struct DragGhost;
#[derive(Component)]
struct GhostFill;
#[derive(Component)]
struct SnapMarker;
pub(super) struct VehicleRenderingPlugin;
impl Plugin for VehicleRenderingPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<crate::presentation::palette::LineMaterials>()
            .add_systems(Startup, setup)
            .add_systems(
                Update,
                update.after(crate::presentation::vehicle_input::VehicleInputSet),
            );
    }
}
fn setup(
    mut commands: Commands,
    mut line_materials: ResMut<crate::presentation::palette::LineMaterials>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    mut theme: ResMut<crate::presentation::appearance::ThemeMaterials>,
) {
    let invalid = theme.add(
        &mut materials,
        crate::presentation::appearance::ThemeRole::Muted,
        0.6,
    );
    commands.insert_resource(PreviewAssets {
        colors: crate::presentation::palette::materials(&mut materials, &mut line_materials, 0.6),
        invalid: invalid.clone(),
    });
    commands
        .spawn((
            DragGhost,
            bevy::camera::visibility::RenderLayers::layer(1),
            Transform::from_xyz(0.0, 0.0, 20.0),
            Visibility::Hidden,
        ))
        .with_children(|p| {
            p.spawn((
                GhostFill,
                bevy::camera::visibility::RenderLayers::layer(1),
                Mesh2d(meshes.add(Rectangle::new(26.0, 13.0))),
                MeshMaterial2d(invalid.clone()),
                Transform::from_xyz(0.0, 0.0, 0.1),
            ));
        });
    commands.spawn((
        SnapMarker,
        bevy::camera::visibility::RenderLayers::layer(1),
        Mesh2d(meshes.add(crate::presentation::shapes::stroked(
            Shape::Circle,
            18.0,
            2.0,
        ))),
        MeshMaterial2d(invalid),
        Transform::from_xyz(0.0, 0.0, 19.0),
        Visibility::Hidden,
    ));
}
fn rail_point(
    target: RailPlacement,
    network: &Network,
    stations: &Query<&Station>,
) -> Option<(Vec2, f32)> {
    Some(
        crate::game::tracks::path_for(network, target.line, target.from, target.to, |entity| {
            stations.get(entity).ok().map(|station| station.position)
        })?
        .sample(target.distance),
    )
}
type Markers<'w, 's> = Query<
    'w,
    's,
    (&'static mut Transform, &'static mut Visibility),
    (With<SnapMarker>, Without<DragGhost>, Without<Train>),
>;
fn update(
    state: Res<VehicleDragState>,
    context: (Res<Network>, Res<PreviewAssets>),
    stations: Query<&Station>,
    trains: Query<(&Train, &Transform), Without<DragGhost>>,
    mut ghosts: Query<(&mut Transform, &mut Visibility), With<DragGhost>>,
    mut markers: Markers,
    mut fills: Query<&mut MeshMaterial2d<ColorMaterial>, With<GhostFill>>,
) {
    let (network, assets) = context;
    let (mut ghost, mut visible) = ghosts.single_mut().unwrap();
    let (mut marker, mut snap_visible) = markers.single_mut().unwrap();
    let Some(drag) = state.drag else {
        *visible = Visibility::Hidden;
        *snap_visible = Visibility::Hidden;
        return;
    };
    *visible = Visibility::Inherited;
    ghost.translation = drag.position.extend(20.0);
    let mut color = network.selected;
    let snap = match drag.target {
        Some(VehicleTarget::Rail(target)) => {
            color = target.line;
            rail_point(target, &network, &stations)
        }
        Some(VehicleTarget::Train(entity)) => trains.get(entity).ok().map(|(t, p)| {
            color = t.line;
            (
                p.translation.truncate(),
                p.rotation.to_euler(EulerRot::XYZ).2,
            )
        }),
        _ => None,
    };
    ghost.rotation = Quat::from_rotation_z(snap.map_or(0.0, |(_, angle)| angle));
    for mut material in &mut fills {
        material.0 = if drag.target.is_some() {
            assets.colors[color].clone()
        } else {
            assets.invalid.clone()
        };
    }
    if let Some((point, _)) = snap {
        marker.translation = point.extend(19.0);
        *snap_visible = Visibility::Inherited;
    } else {
        *snap_visible = Visibility::Hidden;
    }
}

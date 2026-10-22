//! Translucent placement cursor for the selected creative station shape.
use super::{MapCamera, VectorAssets};
use crate::game::{
    creative::{CreativeEditor, EditorTool},
    modes::{GameMode, ModeSelection},
    state::GameState,
    stations::{STATION_RADIUS, Station},
    terrain::Terrain,
};
use bevy::prelude::*;
#[derive(Component)]
pub(super) struct EditorPreview;
type PreviewQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static mut Mesh2d,
        &'static mut MeshMaterial2d<ColorMaterial>,
        &'static mut Transform,
        &'static mut Visibility,
    ),
    With<EditorPreview>,
>;
pub(super) fn preview(
    mut commands: Commands,
    context: (
        Res<ModeSelection>,
        Res<CreativeEditor>,
        Res<State<GameState>>,
        Res<Terrain>,
    ),
    window: Single<&Window>,
    camera: Single<(&Camera, &GlobalTransform), With<MapCamera>>,
    assets: Res<VectorAssets>,
    stations: Query<&Station>,
    mut preview: PreviewQuery,
) {
    let (mode, editor, state, terrain) = context;
    let (camera, global) = *camera;
    let position = window
        .cursor_position()
        .and_then(|p| camera.viewport_to_world_2d(global, p).ok());
    if preview.is_empty() {
        commands.spawn((
            EditorPreview,
            bevy::camera::visibility::RenderLayers::layer(1),
            Mesh2d(assets.shapes[&editor.shape].clone()),
            MeshMaterial2d(assets.editor_preview.clone()),
            Transform::default(),
            Visibility::Hidden,
        ));
        return;
    }
    let (mut mesh, mut material, mut transform, mut visibility) = preview.single_mut().unwrap();
    let position = position.filter(|p| {
        p.x.abs() <= 460.
            && p.y.abs() <= 235.
            && window.focused
            && mode.active == GameMode::Creative
            && editor.tool == EditorTool::Add
            && matches!(state.get(), GameState::Playing | GameState::Paused)
    });
    let Some(position) = position else {
        *visibility = Visibility::Hidden;
        return;
    };
    let valid = terrain.is_land(position, STATION_RADIUS + 8.)
        && stations
            .iter()
            .all(|station| station.position.distance(position) >= 55.);
    mesh.0 = assets.shapes[&editor.shape].clone();
    material.0 = if valid {
        assets.editor_preview.clone()
    } else {
        assets.editor_invalid.clone()
    };
    *transform =
        Transform::from_translation(position.extend(8.)).with_scale(Vec3::splat(STATION_RADIUS));
    *visibility = Visibility::Visible;
}

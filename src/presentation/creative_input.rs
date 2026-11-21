//! Editor tools consume map clicks before route and vehicle input.
use crate::{
    game::{
        creative::{CreativeCommand, CreativeEditor, EditorTool},
        modes::{GameMode, ModeSelection},
        state::GameState,
        stations::{STATION_RADIUS, Station},
    },
    presentation::{interaction::UiButton, scene::MapCamera},
};
use bevy::{ecs::system::SystemParam, prelude::*};
#[derive(SystemParam)]
struct Scene<'w, 's> {
    window: Single<'w, 's, &'static Window>,
    camera: Single<'w, 's, (&'static Camera, &'static GlobalTransform), With<MapCamera>>,
    buttons: Query<'w, 's, (&'static UiButton, &'static GlobalTransform)>,
    stations: Query<'w, 's, (Entity, &'static Station)>,
    mode: Res<'w, ModeSelection>,
    state: crate::game::state::CommandState<'w>,
    editor: ResMut<'w, CreativeEditor>,
    keys: Res<'w, ButtonInput<KeyCode>>,
    mouse: Res<'w, ButtonInput<MouseButton>>,
}
pub struct CreativeInputPlugin;
impl Plugin for CreativeInputPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(
            Update,
            edit.after(crate::application::session::SessionActionsSet)
                .before(crate::presentation::vehicle_input::VehicleInputSet),
        );
    }
}
fn edit(
    mut scene: Scene,
    mut armed: Local<Option<Vec2>>,
    mut requests: MessageWriter<CreativeCommand>,
) {
    if scene.mode.active != GameMode::Creative
        || !matches!(scene.state.get(), GameState::Playing | GameState::Paused)
        || scene.editor.tool == EditorTool::Routes
    {
        *armed = None;
        return;
    }
    if scene.keys.just_pressed(KeyCode::Escape)
        || scene.mouse.just_pressed(MouseButton::Right)
        || !scene.window.focused
    {
        scene.editor.tool = EditorTool::Routes;
        scene.editor.notice.clear();
        *armed = None;
        return;
    }
    let (camera, global) = *scene.camera;
    let units = crate::presentation::input::world_units_per_pixel(camera, global);
    let position = scene
        .window
        .cursor_position()
        .and_then(|p| camera.viewport_to_world_2d(global, p).ok());
    let over_ui = position.is_some_and(|position| {
        scene.buttons.iter().any(|(button, transform)| {
            button.contains_minimum(
                transform,
                position,
                crate::presentation::input::world_units_per_pixel(camera, global),
            )
        })
    });
    if scene.mouse.just_pressed(MouseButton::Left) {
        *armed = position.filter(|_| !over_ui);
    }
    if !scene.mouse.just_released(MouseButton::Left) {
        return;
    }
    let start = armed.take();
    let Some(position) =
        position.filter(|p| !over_ui && start.is_some_and(|start| start.distance(*p) < 6. * units))
    else {
        return;
    };
    let station = scene
        .stations
        .iter()
        .filter(|(_, station)| {
            station.position.distance(position) < (STATION_RADIUS + 10.).max(22. * units)
        })
        .min_by(|(_, a), (_, b)| {
            a.position
                .distance_squared(position)
                .total_cmp(&b.position.distance_squared(position))
        })
        .map(|(entity, _)| entity);
    let request = match scene.editor.tool {
        EditorTool::Add => Some(CreativeCommand::Add {
            position,
            shape: scene.editor.shape,
        }),
        EditorTool::Reshape => station.map(|station| CreativeCommand::Reshape {
            station,
            shape: scene.editor.shape,
        }),
        EditorTool::Delete => station.map(CreativeCommand::Delete),
        EditorTool::Demand => station.map(CreativeCommand::CycleDemand),
        EditorTool::Routes => None,
    };
    if let Some(request) = request {
        requests.write(request);
    }
}

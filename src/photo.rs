//! Clean map export: freeze the session, remove UI, capture, then restore its state.
use crate::{session::SessionAction, state::GameState};
use bevy::{
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
};
use std::path::PathBuf;
#[derive(Resource)]
pub struct Photo {
    pub notice: Option<String>,
    pub last_path: Option<PathBuf>,
    return_to: GameState,
    frames: usize,
    notice_time: f32,
    capture_elapsed: f32,
    generation: u64,
}
impl Default for Photo {
    fn default() -> Self {
        Self {
            notice: None,
            last_path: None,
            return_to: GameState::Paused,
            frames: 0,
            notice_time: 0.,
            capture_elapsed: 0.,
            generation: 0,
        }
    }
}
impl Photo {
    pub(crate) fn notify(&mut self, message: String) {
        self.notice = Some(message);
        self.notice_time = 6.;
    }
}
pub(crate) fn visuals_running(state: Option<Res<State<GameState>>>) -> bool {
    state.is_none_or(|state| *state.get() != GameState::Photo)
}
pub struct PhotoPlugin;
impl Plugin for PhotoPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Photo>()
            .init_resource::<PhotoRequests>()
            .add_systems(
                Update,
                update
                    .after(crate::session::SessionActionsSet)
                    .before(crate::input::MapInputSet),
            );
    }
}
pub(crate) fn path(extension: &str) -> Result<PathBuf, String> {
    let root = std::env::var_os("MINIMETRO_PHOTO_DIR")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .map(|home| PathBuf::from(home).join("Pictures").join("MiniMetro"))
        })
        .ok_or_else(|| "Defina MINIMETRO_PHOTO_DIR para salvar uma foto".to_owned())?;
    std::fs::create_dir_all(&root)
        .map_err(|e| format!("Não foi possível criar a pasta de fotos: {e}"))?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_nanos();
    Ok(root.join(format!("mini-metro-{stamp}.{extension}")))
}
fn update(world: &mut World) {
    // A private message cursor leaves session and UI consumers independent.
    let requests = world.resource_scope(|world, mut cursor: Mut<PhotoRequests>| {
        cursor
            .0
            .read(world.resource::<Messages<SessionAction>>())
            .any(|action| *action == SessionAction::TakePhoto)
    });
    let state = *world.resource::<State<GameState>>().get();
    let delta = world.resource::<Time<Real>>().delta_secs();
    {
        let mut photo = world.resource_mut::<Photo>();
        if photo.notice_time > 0. {
            photo.notice_time -= delta;
            if photo.notice_time <= 0. {
                photo.notice = None;
            }
        }
    }
    if requests
        && matches!(
            state,
            GameState::Playing | GameState::Paused | GameState::GameOver
        )
        && world
            .resource::<crate::progression::WeeklyProgress>()
            .offers
            .is_none()
    {
        let busy = world
            .resource::<crate::input::PointerState>()
            .draft
            .is_some()
            || world
                .resource::<crate::vehicle_input::VehicleDragState>()
                .drag
                .is_some()
            || world.resource::<crate::creative::CreativeEditor>().tool
                != crate::creative::EditorTool::Routes;
        if busy {
            let mut photo = world.resource_mut::<Photo>();
            photo.notice = Some("Conclua ou cancele a edição antes de fotografar".into());
            photo.notice_time = 6.;
        } else {
            let return_to = world
                .resource::<crate::state::GameResult>()
                .return_state(state);
            let mut photo = world.resource_mut::<Photo>();
            photo.return_to = return_to;
            photo.frames = 0;
            photo.capture_elapsed = 0.;
            photo.generation += 1;
            world.resource_mut::<crate::input::PointerState>().hovered = None;
            world
                .resource_mut::<NextState<GameState>>()
                .set(GameState::Photo);
        }
    }
    if state != GameState::Photo {
        return;
    }
    world.resource_mut::<Photo>().frames += 1;
    world.resource_mut::<Photo>().capture_elapsed += delta;
    if world.resource::<Photo>().capture_elapsed > 10. {
        finish(world, Err("A captura excedeu o tempo de espera".into()));
        return;
    }
    if world.resource::<Photo>().frames != 3 {
        return;
    }
    let destination = match path("png") {
        Ok(path) => path,
        Err(error) => {
            finish(world, Err(error));
            return;
        }
    };
    let generation = world.resource::<Photo>().generation;
    world.spawn(Screenshot::primary_window()).observe(
        move |event: On<ScreenshotCaptured>,
              state: Res<State<GameState>>,
              mut photo: ResMut<Photo>,
              mut next: ResMut<NextState<GameState>>| {
            if *state.get() != GameState::Photo || photo.generation != generation {
                return;
            }
            let result = event
                .image
                .clone()
                .try_into_dynamic()
                .map_err(|e| e.to_string())
                .and_then(|image| image.save(&destination).map_err(|e| e.to_string()))
                .map(|()| destination.clone());
            complete(&mut photo, &mut next, result);
        },
    );
}
#[derive(Resource, Default)]
pub struct PhotoRequests(bevy::ecs::message::MessageCursor<SessionAction>);
fn finish(world: &mut World, result: Result<PathBuf, String>) {
    world.resource_scope(|world, mut photo: Mut<Photo>| {
        complete(
            &mut photo,
            &mut world.resource_mut::<NextState<GameState>>(),
            result,
        );
    });
}
fn complete(photo: &mut Photo, next: &mut NextState<GameState>, result: Result<PathBuf, String>) {
    photo.notice = Some(match result {
        Ok(path) => {
            photo.last_path = Some(path.clone());
            format!("Foto salva: {}", path.display())
        }
        Err(error) => format!("Falha ao salvar foto: {error}"),
    });
    photo.notice_time = 6.;
    next.set(photo.return_to);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn success_and_failure_restore_the_original_session_state() {
        for origin in [GameState::Playing, GameState::Paused, GameState::GameOver] {
            let mut photo = Photo {
                return_to: origin,
                ..default()
            };
            let mut next = NextState::default();
            let path = PathBuf::from("/tmp/example-metro.png");
            complete(&mut photo, &mut next, Ok(path.clone()));
            assert_eq!(photo.last_path, Some(path));
            assert!(matches!(&next, NextState::Pending(value) if *value == origin));
            complete(&mut photo, &mut next, Err("read-only directory".into()));
            assert!(
                photo
                    .notice
                    .as_ref()
                    .unwrap()
                    .contains("read-only directory")
            );
            assert!(matches!(&next, NextState::Pending(value) if *value == origin));
            assert_eq!(photo.notice_time, 6.);
        }
    }
}

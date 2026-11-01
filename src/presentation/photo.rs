//! Clean map export: freeze the session, remove UI, capture, then restore its state.
use crate::{
    application::session::{MediaRequest, SessionAction},
    game::state::GameState,
};
use bevy::tasks::{IoTaskPool, Task, futures::check_ready};
use bevy::{
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
};
use std::path::PathBuf;
#[derive(Resource, Default)]
struct PhotoExport(Option<(u64, Task<Result<PathBuf, String>>)>);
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
            .add_observer(notify)
            .init_resource::<PhotoRequests>()
            .init_resource::<PhotoExport>()
            .add_systems(Update, poll_export)
            .add_systems(
                Update,
                update
                    .after(crate::application::session::SessionActionsSet)
                    .before(crate::presentation::input::MapInputSet),
            );
    }
}
fn update(world: &mut World) {
    // The session filters requests before publishing them to media adapters.
    let requests = world.resource_scope(|world, mut cursor: Mut<PhotoRequests>| {
        cursor
            .0
            .read(world.resource::<Messages<MediaRequest>>())
            .any(|request| request.0 == SessionAction::TakePhoto)
    });
    let state = *world.resource::<State<GameState>>().get();
    let requested_state = crate::game::state::command_state(
        world.resource::<State<GameState>>(),
        world.resource::<NextState<GameState>>(),
    );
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
        && world.resource::<PhotoExport>().0.is_none()
        && matches!(
            requested_state,
            GameState::Playing | GameState::Paused | GameState::GameOver
        )
        && world
            .resource::<crate::game::progression::WeeklyProgress>()
            .offers
            .is_none()
    {
        let busy = world
            .resource::<crate::presentation::input::PointerState>()
            .draft
            .is_some()
            || world
                .resource::<crate::presentation::vehicle_input::VehicleDragState>()
                .drag
                .is_some()
            || world
                .resource::<crate::game::creative::CreativeEditor>()
                .tool
                != crate::game::creative::EditorTool::Routes;
        if busy {
            let mut photo = world.resource_mut::<Photo>();
            photo.notice = Some("Conclua ou cancele a edição antes de fotografar".into());
            photo.notice_time = 6.;
        } else {
            let return_to = world
                .resource::<crate::game::state::GameResult>()
                .return_state(requested_state);
            let mut photo = world.resource_mut::<Photo>();
            photo.return_to = return_to;
            photo.frames = 0;
            photo.capture_elapsed = 0.;
            photo.generation += 1;
            world
                .resource_mut::<crate::presentation::input::PointerState>()
                .hovered = None;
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
    let destination = match crate::platform::exports::path("png") {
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
              photo: Res<Photo>,
              mut export: ResMut<PhotoExport>| {
            if *state.get() != GameState::Photo || photo.generation != generation {
                return;
            }
            let image = event.image.clone();
            let destination = destination.clone();
            export.0 = Some((
                generation,
                IoTaskPool::get()
                    .spawn(async move { crate::platform::exports::save_png(image, &destination) }),
            ));
        },
    );
}
fn poll_export(
    mut export: ResMut<PhotoExport>,
    mut photo: ResMut<Photo>,
    mut next: ResMut<NextState<GameState>>,
) {
    let Some((generation, task)) = export.0.as_mut() else {
        return;
    };
    let Some(result) = check_ready(task) else {
        return;
    };
    if *generation == photo.generation {
        complete(&mut photo, &mut next, result);
    }
    export.0 = None;
}
#[derive(Resource, Default)]
pub struct PhotoRequests(bevy::ecs::message::MessageCursor<MediaRequest>);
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
    // A timed-out write may finish later; it must not restore an old state.
    photo.generation += 1;
    next.set(photo.return_to);
}

fn notify(event: On<crate::application::Notification>, mut photo: ResMut<Photo>) {
    photo.notify(event.0.clone());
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

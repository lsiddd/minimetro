//! Bounded map-only GPU snapshots and asynchronous animated GIF export.
use crate::{
    application::{
        media::{CaptureHistory, HEIGHT, History, RestoreHistory, Sample, WIDTH},
        session::{MediaRequest, SessionAction},
    },
    game::state::GameState,
    platform::exports::write_file,
    presentation::photo::Photo,
};
use bevy::{
    camera::{RenderTarget, visibility::RenderLayers},
    prelude::*,
    render::{
        render_resource::TextureFormat,
        view::screenshot::{Screenshot, ScreenshotCaptured},
    },
    tasks::{AsyncComputeTaskPool, Task, futures::check_ready},
};
use std::{path::PathBuf, sync::Arc};

struct Capture {
    id: u64,
    elapsed: f32,
    warmup: u8,
    started: f64,
    final_frame: bool,
}
struct Processed {
    sample: Sample,
    final_frame: bool,
}
#[derive(Resource, Default)]
pub struct Timelapse {
    pub last_path: Option<PathBuf>,
    history: History,
    capture: Option<Capture>,
    processing: Option<Task<Processed>>,
    exporting: Option<Task<Result<PathBuf, String>>>,
    requested: bool,
    serial: u64,
    requests: bevy::ecs::message::MessageCursor<MediaRequest>,
}
impl Timelapse {
    pub(crate) fn saved_history(&self) -> History {
        self.history.clone()
    }
    pub(crate) fn restore_history(&mut self, history: History) {
        self.reset();
        self.history = history;
    }
    pub fn frame_count(&self) -> usize {
        self.history.samples.len()
    }
    pub fn is_exporting(&self) -> bool {
        self.requested || self.exporting.is_some()
    }
    /// Outstanding capture/processing/export work, useful for stability diagnostics.
    pub fn pending_work(&self) -> usize {
        usize::from(self.capture.is_some())
            + usize::from(self.processing.is_some())
            + usize::from(self.exporting.is_some())
    }
    pub(crate) fn reset(&mut self) {
        self.history = default();
        self.capture = None;
        self.processing = None;
        self.requested = false;
        // Invalidate delayed GPU callbacks; an already-writing export may finish.
        self.serial = self.serial.wrapping_add(1);
    }
}

#[derive(Component)]
struct RecordingCamera;
#[derive(Resource)]
struct Target {
    camera: Entity,
    image: Handle<Image>,
}
pub struct TimelapsePlugin;
impl Plugin for TimelapsePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Timelapse>()
            .add_observer(reset_session)
            .add_observer(capture_history)
            .add_observer(restore_history)
            .add_systems(Startup, setup)
            .add_systems(Last, update);
    }
}
fn setup(mut commands: Commands, mut images: ResMut<Assets<Image>>) {
    let image = images.add(Image::new_target_texture(
        WIDTH.into(),
        HEIGHT.into(),
        TextureFormat::Rgba8UnormSrgb,
        None,
    ));
    let camera = commands
        .spawn((
            Camera2d,
            Camera {
                order: -1,
                is_active: false,
                ..default()
            },
            RenderTarget::Image(image.clone().into()),
            RecordingCamera,
            RenderLayers::layer(0),
            Msaa::Sample4,
        ))
        .id();
    commands.insert_resource(Target { camera, image });
}
fn clean(world: &World) -> bool {
    world
        .resource::<crate::presentation::input::PointerState>()
        .draft
        .is_none()
        && world
            .resource::<crate::presentation::vehicle_input::VehicleDragState>()
            .drag
            .is_none()
        && world
            .resource::<crate::game::creative::CreativeEditor>()
            .tool
            == crate::game::creative::EditorTool::Routes
}
fn camera_active(world: &mut World, camera: Entity, active: bool) {
    if world.get::<Camera>(camera).unwrap().is_active != active {
        world.get_mut::<Camera>(camera).unwrap().is_active = active;
    }
}
fn update(world: &mut World) {
    let requested = world.resource_scope(|world, mut recording: Mut<Timelapse>| {
        recording
            .requests
            .read(world.resource::<Messages<MediaRequest>>())
            .any(|request| request.0 == SessionAction::ExportTimelapse)
    });
    let state = crate::game::state::command_state(
        world.resource::<State<GameState>>(),
        world.resource::<NextState<GameState>>(),
    );
    let allowed = matches!(
        state,
        GameState::Playing | GameState::Paused | GameState::GameOver
    ) && world
        .resource::<crate::game::progression::WeeklyProgress>()
        .offers
        .is_none();
    if requested && allowed {
        if !clean(world) {
            world
                .resource_mut::<Photo>()
                .notify("Conclua ou cancele a edição antes de salvar a animação".into());
        } else if !world.resource::<Timelapse>().is_exporting() {
            world.resource_mut::<Timelapse>().requested = true;
            world
                .resource_mut::<Photo>()
                .notify("Preparando animação…".into());
        }
    }
    let processed = world
        .resource_mut::<Timelapse>()
        .processing
        .as_mut()
        .and_then(check_ready);
    if let Some(processed) = processed {
        let mut recording = world.resource_mut::<Timelapse>();
        recording.processing = None;
        if processed.final_frame && recording.requested {
            recording.requested = false;
            let mut samples = recording.history.samples.clone();
            samples.push(processed.sample);
            match crate::platform::exports::path("gif") {
                Ok(destination) => {
                    recording.exporting = Some(AsyncComputeTaskPool::get().spawn(async move {
                        write_file(&destination, &samples).map(|()| destination)
                    }));
                }
                Err(error) => world
                    .resource_mut::<Photo>()
                    .notify(format!("Falha ao salvar animação: {error}")),
            }
        } else if !processed.final_frame {
            recording.history.push(processed.sample);
        }
    }
    let exported = world
        .resource_mut::<Timelapse>()
        .exporting
        .as_mut()
        .and_then(check_ready);
    if let Some(result) = exported {
        world.resource_mut::<Timelapse>().exporting = None;
        let message = match result {
            Ok(path) => {
                world.resource_mut::<Timelapse>().last_path = Some(path.clone());
                format!("Animação salva: {}", path.display())
            }
            Err(error) => format!("Falha ao salvar animação: {error}"),
        };
        world.resource_mut::<Photo>().notify(message);
    }
    let camera = world.resource::<Target>().camera;
    let now = world.resource::<Time<Real>>().elapsed_secs_f64();
    let elapsed = world.resource::<crate::game::state::GameClock>().elapsed;
    if world
        .resource::<Timelapse>()
        .capture
        .as_ref()
        .is_some_and(|capture| now - capture.started > 10.)
    {
        let mut recording = world.resource_mut::<Timelapse>();
        recording.capture = None;
        recording.history.next_at = elapsed + recording.history.interval;
        if recording.requested {
            recording.requested = false;
            world
                .resource_mut::<Photo>()
                .notify("Falha ao salvar animação: a captura excedeu o tempo de espera".into());
        }
    }
    if world.resource::<Timelapse>().capture.is_some() && !clean(world) {
        world.resource_mut::<Timelapse>().capture = None;
        camera_active(world, camera, false);
        return;
    }
    if world.resource::<Timelapse>().capture.is_some() {
        let ready = {
            let mut recording = world.resource_mut::<Timelapse>();
            let capture = recording.capture.as_mut().unwrap();
            if capture.warmup == 0 {
                false
            } else {
                capture.warmup -= 1;
                capture.warmup == 0
            }
        };
        if ready {
            capture(world);
        }
        return;
    }
    camera_active(world, camera, false);
    if world.resource::<Timelapse>().processing.is_some() {
        return;
    }
    let final_frame = world.resource::<Timelapse>().requested;
    let due = allowed
        && clean(world)
        && (final_frame
            || (state == GameState::Playing
                && world
                    .resource::<crate::game::state::SessionStatus>()
                    .started
                && elapsed >= world.resource::<Timelapse>().history.next_at));
    if !due {
        return;
    }
    let Some((projection, transform)) = world
        .query_filtered::<(&Projection, &Transform), With<crate::presentation::scene::MapCamera>>()
        .iter(world)
        .next()
        .map(|(p, t)| (p.clone(), *t))
    else {
        return;
    };
    world.entity_mut(camera).insert((projection, transform));
    camera_active(world, camera, true);
    let mut recording = world.resource_mut::<Timelapse>();
    recording.serial = recording.serial.wrapping_add(1);
    recording.capture = Some(Capture {
        id: recording.serial,
        elapsed,
        warmup: 2,
        started: now,
        final_frame,
    });
}
fn capture(world: &mut World) {
    let id = world.resource::<Timelapse>().capture.as_ref().unwrap().id;
    let image = world.resource::<Target>().image.clone();
    world.spawn(Screenshot::image(image)).observe(
        move |event: On<ScreenshotCaptured>,
              mut recording: ResMut<Timelapse>,
              mut photo: ResMut<Photo>| {
            if !recording
                .capture
                .as_ref()
                .is_some_and(|capture| capture.id == id)
            {
                return;
            }
            let capture = recording.capture.take().unwrap();
            let pixels = match event.image.clone().try_into_dynamic() {
                Ok(image) => image.to_rgba8().into_raw(),
                Err(error) => {
                    if recording.requested {
                        recording.requested = false;
                        photo.notify(format!("Falha ao salvar animação: {error}"));
                    }
                    recording.history.next_at = capture.elapsed + recording.history.interval;
                    return;
                }
            };
            recording.processing = Some(AsyncComputeTaskPool::get().spawn(async move {
                let mut pixels = pixels;
                let frame = gif::Frame::from_rgba_speed(WIDTH, HEIGHT, &mut pixels, 10);
                Processed {
                    sample: Sample {
                        elapsed: capture.elapsed,
                        frame: Arc::new(frame),
                    },
                    final_frame: capture.final_frame,
                }
            }));
        },
    );
}

fn reset_session(
    _event: On<crate::application::session::SessionReset>,
    mut timelapse: ResMut<Timelapse>,
) {
    timelapse.reset();
}

fn capture_history(mut event: On<CaptureHistory>, timelapse: Res<Timelapse>) {
    event.history = Some(timelapse.saved_history());
}
fn restore_history(event: On<RestoreHistory>, mut timelapse: ResMut<Timelapse>) {
    timelapse.restore_history(event.0.clone());
}

#[cfg(test)]
mod tests;

//! Bounded map-only GPU snapshots and asynchronous animated GIF export.
use crate::{photo::Photo, session::SessionAction, state::GameState};
use bevy::{
    camera::{RenderTarget, visibility::RenderLayers},
    prelude::*,
    render::{
        render_resource::TextureFormat,
        view::screenshot::{Screenshot, ScreenshotCaptured},
    },
    tasks::{AsyncComputeTaskPool, Task, futures::check_ready},
};
use std::{
    io::Write,
    path::{Path, PathBuf},
    sync::Arc,
};

pub const WIDTH: u16 = 640;
pub const HEIGHT: u16 = 400;
const MAX_FRAMES: usize = 64;

#[derive(Clone)]
struct Sample {
    elapsed: f32,
    frame: Arc<gif::Frame<'static>>,
}
#[derive(Clone)]
pub(crate) struct History {
    samples: Vec<Sample>,
    interval: f32,
    next_at: f32,
}
impl Default for History {
    fn default() -> Self {
        Self {
            samples: Vec::new(),
            interval: crate::state::DAY_SECONDS,
            next_at: 0.5,
        }
    }
}
impl History {
    fn push(&mut self, sample: Sample) {
        if self.samples.len() == MAX_FRAMES {
            let mut index = 0;
            self.samples.retain(|_| {
                let keep = index % 2 == 0;
                index += 1;
                keep
            });
            self.interval *= 2.;
        }
        self.next_at = sample.elapsed + self.interval;
        self.samples.push(sample);
    }
}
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
    requests: bevy::ecs::message::MessageCursor<SessionAction>,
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
    pub(crate) fn reset(&mut self) {
        self.history = default();
        self.capture = None;
        self.processing = None;
        self.requested = false;
        // Invalidate delayed GPU callbacks; an already-writing export may finish.
        self.serial = self.serial.wrapping_add(1);
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
struct ArchivedHistory {
    elapsed: Vec<f32>,
    interval: f32,
    next_at: f32,
    gif: Vec<u8>,
}
impl serde::Serialize for History {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut gif = Vec::new();
        if !self.samples.is_empty() {
            encode(&mut gif, &self.samples).map_err(serde::ser::Error::custom)?;
        }
        ArchivedHistory {
            elapsed: self.samples.iter().map(|sample| sample.elapsed).collect(),
            interval: self.interval,
            next_at: self.next_at,
            gif,
        }
        .serialize(serializer)
    }
}
impl<'de> serde::Deserialize<'de> for History {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error;
        let archive = ArchivedHistory::deserialize(deserializer)?;
        let invalid = || D::Error::custom("invalid timelapse archive");
        if archive.elapsed.len() > MAX_FRAMES
            || !archive.interval.is_finite()
            || archive.interval <= 0.
            || !archive.next_at.is_finite()
            || archive.next_at < 0.
            || archive
                .elapsed
                .iter()
                .any(|time| !time.is_finite() || *time < 0.)
            || archive.elapsed.windows(2).any(|pair| pair[0] > pair[1])
        {
            return Err(invalid());
        }
        let mut samples = Vec::new();
        if !archive.gif.is_empty() {
            let mut decoder = gif::DecodeOptions::new()
                .read_info(archive.gif.as_slice())
                .map_err(D::Error::custom)?;
            if decoder.width() != WIDTH || decoder.height() != HEIGHT {
                return Err(invalid());
            }
            let global = decoder.global_palette().map(<[u8]>::to_vec);
            while let Some(frame) = decoder.read_next_frame().map_err(D::Error::custom)? {
                let elapsed = *archive.elapsed.get(samples.len()).ok_or_else(invalid)?;
                if frame.width != WIDTH
                    || frame.height != HEIGHT
                    || frame.left != 0
                    || frame.top != 0
                {
                    return Err(invalid());
                }
                let palette = frame
                    .palette
                    .as_ref()
                    .or(global.as_ref())
                    .ok_or_else(invalid)?;
                samples.push(Sample {
                    elapsed,
                    frame: Arc::new(gif::Frame::from_palette_pixels(
                        WIDTH,
                        HEIGHT,
                        frame.buffer.to_vec(),
                        palette.clone(),
                        None,
                    )),
                });
            }
        }
        if samples.len() != archive.elapsed.len() {
            return Err(invalid());
        }
        Ok(Self {
            samples,
            interval: archive.interval,
            next_at: archive.next_at,
        })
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
        .resource::<crate::input::PointerState>()
        .draft
        .is_none()
        && world
            .resource::<crate::vehicle_input::VehicleDragState>()
            .drag
            .is_none()
        && world.resource::<crate::creative::CreativeEditor>().tool
            == crate::creative::EditorTool::Routes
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
            .read(world.resource::<Messages<SessionAction>>())
            .any(|action| *action == SessionAction::ExportTimelapse)
    });
    let state = *world.resource::<State<GameState>>().get();
    let allowed = matches!(
        state,
        GameState::Playing | GameState::Paused | GameState::GameOver
    ) && world
        .resource::<crate::progression::WeeklyProgress>()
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
            match crate::photo::path("gif") {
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
    let elapsed = world.resource::<crate::state::GameClock>().elapsed;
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
                && world.resource::<crate::session::SessionStatus>().started
                && elapsed >= world.resource::<Timelapse>().history.next_at));
    if !due {
        return;
    }
    let Some((projection, transform)) = world
        .query_filtered::<(&Projection, &Transform), With<crate::rendering::MapCamera>>()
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
fn encode(writer: impl Write, samples: &[Sample]) -> Result<(), String> {
    let first = samples.first().ok_or("A animação não tem quadros")?;
    let mut encoder = gif::Encoder::new(writer, first.frame.width, first.frame.height, &[])
        .map_err(|e| e.to_string())?;
    encoder
        .set_repeat(gif::Repeat::Infinite)
        .map_err(|e| e.to_string())?;
    for (index, sample) in samples.iter().enumerate() {
        if sample.frame.width != first.frame.width || sample.frame.height != first.frame.height {
            return Err("Os quadros têm tamanhos diferentes".into());
        }
        let mut frame = (*sample.frame).clone();
        frame.delay = if index + 1 == samples.len() {
            200
        } else if index == 0 {
            100
        } else {
            35
        };
        encoder.write_frame(&frame).map_err(|e| e.to_string())?;
    }
    encoder.into_inner().map_err(|e| e.to_string())?;
    Ok(())
}
fn write_file(destination: &Path, samples: &[Sample]) -> Result<(), String> {
    let temporary = destination.with_extension("gif.part");
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(|e| e.to_string())?;
    let result = (|| {
        let mut writer = std::io::BufWriter::new(file);
        encode(&mut writer, samples)?;
        writer.flush().map_err(|e| e.to_string())?;
        drop(writer);
        std::fs::rename(&temporary, destination).map_err(|e| e.to_string())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(temporary);
    }
    result
}

#[cfg(test)]
#[path = "timelapse_tests.rs"]
mod tests;

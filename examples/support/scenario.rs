//! Condition-driven stages shared by the native regression examples.
use bevy::{
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
    time::TimeUpdateStrategy,
};
use mini_metro::{
    application::session::SessionAction,
    presentation::{interaction::UiButton, scene::MapCamera},
};
use std::time::{Duration, Instant};

pub struct SupportPlugin;

#[derive(Resource, Default)]
pub struct RenderReady {
    usable: bool,
    pending: bool,
    revision: u64,
}

impl Plugin for SupportPlugin {
    fn build(&self, app: &mut App) {
        setup(app).add_systems(Last, probe_frame);
    }
}

/// Media scenarios observe the game's own captures after the initial rendered frame.
pub fn media_support(app: &mut App) {
    setup(app).add_systems(
        Last,
        probe_frame.run_if(|probe: Res<RenderReady>| !probe.usable),
    );
}

fn setup(app: &mut App) -> &mut App {
    app.init_resource::<RenderReady>()
        .init_resource::<Flow>()
        // Preferences and session persistence consume the exit in PostUpdate and Last.
        .add_systems(PreUpdate, exit_after_captures)
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_nanos(
            16_666_667,
        )))
}

fn exit_after_captures(
    flow: Res<Flow>,
    captures: Query<&Screenshot>,
    recording: Res<mini_metro::presentation::timelapse::Timelapse>,
    mut exit: MessageWriter<bevy::app::AppExit>,
) {
    if flow.finished && captures.is_empty() && recording.pending_work() == 0 {
        exit.write(bevy::app::AppExit::Success);
    }
}

fn probe_frame(
    mut probe: ResMut<RenderReady>,
    cameras: Query<&Camera, With<MapCamera>>,
    flow: Res<Flow>,
    captures: Query<&Screenshot>,
    exits: Res<Messages<bevy::app::AppExit>>,
    mut commands: Commands,
) {
    if flow.finished
        || (probe.usable && probe.revision == flow.revision)
        || probe.pending
        || !captures.is_empty()
        || !exits.is_empty()
        || !cameras.iter().any(|c| c.logical_viewport_size().is_some())
    {
        return;
    }
    probe.pending = true;
    let revision = flow.revision;
    commands.spawn(Screenshot::primary_window()).observe(
        move |event: On<ScreenshotCaptured>, mut probe: ResMut<RenderReady>| {
            // The corner legitimately contains a vignette in menus and modals.
            // Wait for a rendered scene with contrast instead of requiring one
            // theme's unprocessed clear color at that unstable pixel.
            let mut minimum = 1_f32;
            let mut maximum = 0_f32;
            for y in 0..20 {
                for x in 0..32 {
                    let color = event
                        .image
                        .get_color_at(
                            x * (event.image.width() - 1) / 31,
                            y * (event.image.height() - 1) / 19,
                        )
                        .expect("Readable frame")
                        .to_srgba();
                    let luminance = (color.red + color.green + color.blue) / 3.;
                    minimum = minimum.min(luminance);
                    maximum = maximum.max(luminance);
                }
            }
            probe.usable = maximum > 0.2 && maximum - minimum > 0.03;
            probe.pending = false;
            if probe.usable {
                probe.revision = revision;
            }
        },
    );
}

/// Wait for pending screenshots and UI transitions before changing the scene.
pub fn ready(
    probe: Res<RenderReady>,
    flow: Res<Flow>,
    captures: Query<&Screenshot>,
    text: Query<&TextColor>,
) -> bool {
    !flow.finished
        && probe.usable
        && probe.revision == flow.revision
        && captures.is_empty()
        && text.iter().all(|c| c.0.alpha() >= 0.99)
}

/// Media scenarios must keep observing while their asynchronous capture is active.
pub fn observing_media(probe: Res<RenderReady>, flow: Res<Flow>) -> bool {
    probe.usable && !flow.finished
}

/// After the last gesture or capture, run every fixed tick of long passenger trips
/// without requiring a hardware-rendered frame for each fraction of a second.
pub fn advance_journeys(world: &mut World) {
    let interval = Duration::from_secs(1);
    world
        .resource_mut::<Time<Virtual>>()
        .set_max_delta(interval);
    world.insert_resource(TimeUpdateStrategy::ManualDuration(interval));
}

pub fn focus(world: &mut World) {
    if let Some(mut window) = world.query::<&mut Window>().iter_mut(world).next() {
        window.bypass_change_detection().focused = true;
    }
}

/// Press the visible control through the same window coordinates as a player.
pub fn press_button(world: &mut World, action: SessionAction) -> bool {
    let mut buttons = world.query::<(&UiButton, &GlobalTransform)>();
    let Some((_, transform)) = buttons
        .iter(world)
        .find(|(button, _)| button.action == action)
    else {
        return false;
    };
    let position = transform.translation();
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
    let (camera, global) = cameras.single(world).unwrap();
    let Ok(cursor) = camera.world_to_viewport(global, position) else {
        return false;
    };
    if !camera
        .logical_viewport_rect()
        .is_some_and(|rect| rect.contains(cursor))
    {
        return false;
    }
    world
        .query::<&mut Window>()
        .single_mut(world)
        .unwrap()
        .bypass_change_detection()
        .set_cursor_position(Some(cursor));
    world
        .resource_mut::<ButtonInput<MouseButton>>()
        .press(MouseButton::Left);
    true
}

pub fn stations_revealed(world: &mut World) -> bool {
    use mini_metro::game::stations::Station;
    let count = world.query::<&Station>().iter(world).count();
    let mut transforms = world.query_filtered::<&Transform, With<Station>>();
    transforms.iter(world).count() == count && transforms.iter(world).all(|t| t.scale.x >= 0.999)
}

pub fn queue_revealed(world: &mut World, station: Entity) -> bool {
    world
        .query::<(&ChildOf, &Transform)>()
        .iter(world)
        .any(|(parent, t)| {
            parent.parent() == station
                && t.translation.x == 17.0
                && t.translation.y == 5.0
                && t.scale.x >= 3.84
        })
}

/// Stage names describe actions/outcomes, never frame numbers. Each stage runs once
/// after its own predicate succeeds; bounded polling only determines failure time.
#[derive(Resource, Debug, Default)]
pub struct Flow {
    finished: bool,
    revision: u64,
    index: usize,
    entered: Option<Instant>,
    polls: u32,
    observed: Duration,
    waiting: Option<&'static str>,
}

impl Flow {
    /// Stop driving the scenario while outstanding GPU readbacks and exports drain.
    pub fn finish(&mut self) {
        self.finished = true;
    }

    pub fn step(&mut self, stages: &[&'static str]) -> &'static str {
        let name = stages.get(self.index).copied().unwrap_or("finished");
        let entered = self.entered.get_or_insert_with(Instant::now);
        self.polls += 1;
        assert!(
            entered.elapsed() < Duration::from_secs(120) && self.polls <= 15_000,
            "Timed out waiting for stage {name:?} after {} observations ({:.1}s)",
            self.polls,
            entered.elapsed().as_secs_f64()
        );
        name
    }

    pub fn wait(&mut self, satisfied: bool, description: &'static str) -> bool {
        if !satisfied && self.waiting != Some(description) {
            println!("  awaiting {description}");
            self.waiting = Some(description);
        }
        satisfied
    }

    pub fn observe_for(&mut self, delta: Duration, duration: Duration) -> bool {
        self.observed += delta;
        self.observed >= duration
    }

    pub fn advance(&mut self) {
        self.revision = self.revision.wrapping_add(1);
        self.index += 1;
        self.entered = None;
        self.polls = 0;
        self.observed = Duration::ZERO;
        self.waiting = None;
    }
}

// Assertions about eventual outcomes become bounded waits. Invariants and pixel
// assertions stay ordinary asserts, outside these stage-only macros.

macro_rules! await_condition {
    ($flow:expr, $condition:expr $(, $($message:tt)*)?) => {{
        let satisfied = $condition;
        if !$flow.wait(satisfied, stringify!($condition)) {
            return;
        }
    }};
}

macro_rules! await_equal {
    ($flow:expr, $actual:expr, $expected:expr $(, $($message:tt)*)?) => {{
        let satisfied = $actual == $expected;
        if !$flow.wait(
            satisfied,
            concat!(stringify!($actual), " == ", stringify!($expected)),
        ) {
            return;
        }
    }};
}

macro_rules! await_click {
    ($flow:expr, $world:expr, $action:expr $(,)?) => {{
        if !$flow.wait(
            $crate::scenario::press_button($world, $action),
            concat!("visible button ", stringify!($action)),
        ) {
            return;
        }
    }};
}

macro_rules! await_scene_click {
    ($flow:expr, $scene:expr, $action:expr $(,)?) => {{
        let action = $action;
        let available = $scene
            .buttons
            .iter()
            .any(|(button, _)| button.action == action);
        await_condition!(
            $flow,
            available,
            "Requested button must exist before clicking"
        );
        click(&mut $scene, action);
    }};
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finished_media_waits_for_the_renderer_to_release_its_capture() {
        let mut app = App::new();
        app.add_plugins(media_support)
            .init_resource::<mini_metro::presentation::timelapse::Timelapse>();
        app.world_mut().resource_mut::<RenderReady>().usable = true;
        app.world_mut().resource_mut::<Flow>().finish();
        let capture = app.world_mut().spawn(Screenshot::primary_window()).id();
        app.update();
        assert!(app.should_exit().is_none());
        app.world_mut().despawn(capture);
        app.update();
        assert!(matches!(
            app.should_exit(),
            Some(bevy::app::AppExit::Success)
        ));
    }
}

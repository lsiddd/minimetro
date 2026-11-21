//! Condition-driven stages shared by the native regression examples.
use bevy::{
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
    time::TimeUpdateStrategy,
};
use mini_metro::presentation::scene::MapCamera;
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
        app.init_resource::<RenderReady>()
            .init_resource::<Flow>()
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_nanos(
                16_666_667,
            )))
            .add_systems(Last, probe_frame);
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
    if (probe.usable && probe.revision == flow.revision)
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

/// Do not mutate a scene while its screenshot is in flight or UI is fading in.
#[allow(dead_code)] // Media observers use `initialized` while captures are in flight.
pub fn ready(
    probe: Res<RenderReady>,
    flow: Res<Flow>,
    captures: Query<&Screenshot>,
    text: Query<&TextColor>,
) -> bool {
    probe.usable
        && probe.revision == flow.revision
        && captures.is_empty()
        && text.iter().all(|c| c.0.alpha() >= 0.99)
}

/// Media scenarios must keep observing while their asynchronous capture is active.
#[allow(dead_code)] // Only photo/GIF scenarios need to observe in-flight captures.
pub fn initialized(probe: Res<RenderReady>) -> bool {
    probe.usable
}

#[allow(dead_code)] // Drivers with a Scene parameter set the same flag directly.
pub fn focus(world: &mut World) {
    if let Some(mut window) = world.query::<&mut Window>().iter_mut(world).next() {
        window.bypass_change_detection().focused = true;
    }
}

#[allow(dead_code)] // Pixel probes of station outlines require their completed appearance.
pub fn stations_revealed(world: &mut World) -> bool {
    use mini_metro::game::stations::Station;
    let count = world.query::<&Station>().iter(world).count();
    let mut transforms = world.query_filtered::<&Transform, With<Station>>();
    transforms.iter(world).count() == count && transforms.iter(world).all(|t| t.scale.x >= 0.999)
}

#[allow(dead_code)] // Queue glyphs grow independently of the passenger model.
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
    revision: u64,
    index: usize,
    entered: Option<Instant>,
    polls: u32,
    observed: Duration,
    waiting: Option<&'static str>,
}

impl Flow {
    pub fn step(&mut self, stages: &[&'static str]) -> &'static str {
        let name = stages.get(self.index).copied().unwrap_or("finished");
        let entered = self.entered.get_or_insert_with(|| {
            println!("Waiting for stage: {name}");
            std::fs::write(
                super::artifacts::path("scenario-stage.txt"),
                format!("stage={name}\n"),
            )
            .expect("Write scenario progress");
            Instant::now()
        });
        self.polls += 1;
        assert!(
            entered.elapsed() < Duration::from_secs(120) && self.polls <= 15_000,
            "Timed out waiting for stage {name:?} after {} observations ({:.1}s)",
            self.polls,
            entered.elapsed().as_secs_f64()
        );
        name
    }

    #[allow(dead_code)] // Some examples only request a capture and verify its callback.
    pub fn wait(&mut self, satisfied: bool, description: &'static str) -> bool {
        if !satisfied && self.waiting != Some(description) {
            println!("  awaiting {description}");
            self.waiting = Some(description);
        }
        satisfied
    }

    #[allow(dead_code)] // Only scenarios that measure a duration need this method.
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
#[allow(unused_macros)]
macro_rules! await_condition {
    ($flow:expr, $condition:expr $(, $($message:tt)*)?) => {{
        let satisfied = $condition;
        if !$flow.wait(satisfied, stringify!($condition)) {
            return;
        }
    }};
}

#[allow(unused_macros)]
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

#[allow(unused_macros)]
macro_rules! await_click {
    ($flow:expr, $world:expr, $action:expr $(,)?) => {{
        let action = $action;
        let available = $world
            .query::<&mini_metro::presentation::interaction::UiButton>()
            .iter($world)
            .any(|button| button.action == action);
        await_condition!(
            $flow,
            available,
            "Requested button must exist before clicking"
        );
        click($world, action);
    }};
}

#[allow(unused_macros)]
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

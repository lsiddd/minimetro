//! Native playback, real UI mute controls, pause, delivery and restart checks.
#[path = "support/artifacts.rs"]
mod artifacts;
use bevy::{
    app::AppExit,
    input::InputSystems,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
    time::TimeUpdateStrategy,
};
use mini_metro::{
    application::{
        audio::{AudioCue, AudioPlaybackSet, AudioScoreSet, AudioTelemetry, SoundQueue},
        session::SessionAction,
        settings::AudioSettings,
    },
    game::{
        network::Network,
        passengers::{Passenger, PassengerDemand, PassengerStats, StationQueue},
        simulation::Train,
        stations::{Shape, Station},
        terrain::Terrain,
    },
    platform::audio::MAX_VOICES,
    presentation::scene::MapCamera,
};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
#[derive(Resource, Default)]
struct Scenario {
    frame: u32,
    submitted: u64,
    paused: u64,
    captured: bool,
}
fn main() {
    mini_metro::build_app()
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1. / 60.,
        )))
        .init_resource::<Scenario>()
        .add_systems(PreUpdate, drive.after(InputSystems))
        .add_systems(
            PostUpdate,
            stress.after(AudioScoreSet).before(AudioPlaybackSet),
        )
        .run();
}
fn stress(scenario: Res<Scenario>, mut queue: ResMut<SoundQueue>) {
    if scenario.frame == 50 {
        queue
            .cues
            .extend((0..32).map(|index| AudioCue::Train(index % 7)));
    }
}
fn phase(label: &str) {
    println!(
        "AUDIO_PHASE {label} {}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs_f64()
    );
}
fn click(world: &mut World, action: SessionAction) {
    let mut buttons = world.query::<(
        &mini_metro::presentation::interaction::UiButton,
        &GlobalTransform,
    )>();
    let position = buttons
        .iter(world)
        .find(|(button, _)| button.action == action)
        .expect("Visible button")
        .1
        .translation();
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
    let (camera, global) = cameras.single(world).unwrap();
    let cursor = camera.world_to_viewport(global, position).unwrap();
    let mut windows = world.query::<&mut Window>();
    let mut window = windows.single_mut(world).unwrap();
    let window = window.bypass_change_detection();
    window.focused = true;
    window.set_cursor_position(Some(cursor));
    world
        .resource_mut::<ButtonInput<MouseButton>>()
        .press(MouseButton::Left);
}
fn drive(world: &mut World) {
    world.resource_mut::<Scenario>().frame += 1;
    let frame = world.resource::<Scenario>().frame;
    assert!(world.resource::<AudioTelemetry>().active_voices <= MAX_VOICES);
    if matches!(frame, 11 | 66 | 71 | 81 | 341 | 351 | 361) {
        world
            .resource_mut::<ButtonInput<MouseButton>>()
            .release(MouseButton::Left);
    }
    match frame {
        10 => click(world, SessionAction::NewGame),
        20 => {
            assert!(
                world.resource::<AudioTelemetry>().device_available,
                "A playback device is required for this smoke test"
            );
            world.resource_mut::<PassengerDemand>().enabled = false;
            let mut old = world.query_filtered::<Entity, Or<(With<Station>, With<Train>)>>();
            let entities = old.iter(world).collect::<Vec<_>>();
            for entity in entities {
                world.despawn(entity);
            }
            *world.resource_mut::<Network>() = default();
            *world.resource_mut::<Terrain>() = default();
            let from = world
                .spawn(Station {
                    shape: Shape::Circle,
                    position: Vec2::new(-100., 0.),
                })
                .id();
            let to = world
                .spawn(Station {
                    shape: Shape::Square,
                    position: Vec2::new(100., 0.),
                })
                .id();
            world
                .get_mut::<StationQueue>(from)
                .unwrap()
                .passengers
                .extend([Passenger::new(Shape::Square); 12]);
            world.resource_mut::<PassengerStats>().generated = 12;
            world.resource_mut::<Network>().lines[0].stops = vec![from, to];
        }
        40 => phase("playing"),
        55 => {
            assert!(world.resource::<AudioTelemetry>().evicted > 0);
        }
        65 => click(world, SessionAction::Pause),
        80 => click(world, SessionAction::Resume),
        70 => {
            world.resource_mut::<Scenario>().submitted =
                world.resource::<AudioTelemetry>().submitted;
            assert!(world.resource::<Scenario>().submitted > 0);
            click(world, SessionAction::ToggleAudio);
        }
        75 => {
            assert!(!world.resource::<AudioSettings>().enabled);
            assert_eq!(world.resource::<AudioTelemetry>().active_voices, 0);
            phase("muted");
        }
        100 => {
            phase("unmute");
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::KeyM);
        }
        101 => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::KeyM);
        }
        150 => {
            assert!(
                world.resource::<AudioTelemetry>().submitted
                    > world.resource::<Scenario>().submitted
            );
        }
        160 => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::Space);
        }
        161 => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::Space);
        }
        165 => {
            assert_eq!(world.resource::<AudioTelemetry>().active_voices, 0);
            world.resource_mut::<Scenario>().paused = world.resource::<AudioTelemetry>().submitted;
            phase("paused");
        }
        195 => {
            assert_eq!(
                world.resource::<AudioTelemetry>().submitted,
                world.resource::<Scenario>().paused
            );
        }
        200 => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::Space);
        }
        201 => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::Space);
        }
        205 => phase("resumed"),
        330 => {
            assert!(world.resource::<PassengerStats>().delivered >= 6);
        }
        340 => click(world, SessionAction::Menu),
        350 => click(world, SessionAction::ToggleAudio),
        360 => click(world, SessionAction::NewGame),
        375 => {
            assert!(!world.resource::<AudioSettings>().enabled);
            assert_eq!(world.resource::<AudioTelemetry>().active_voices, 0);
            world.spawn(Screenshot::primary_window()).observe(
                |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
                    event
                        .image
                        .clone()
                        .try_into_dynamic()
                        .unwrap()
                        .save(artifacts::path("/tmp/mini-metro-audio.png"))
                        .unwrap();
                    scenario.captured = true;
                },
            );
        }
        400 => {
            assert!(world.resource::<Scenario>().captured);
            println!(
                "Verified native sound output, real mute button/M, pause silence, deliveries, voice limit and preference across restart"
            );
            world.write_message(AppExit::Success);
        }
        _ => {}
    }
}

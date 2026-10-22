//! Native playback, real UI mute controls, pause, delivery and restart checks.
#[path = "support/artifacts.rs"]
mod artifacts;
#[macro_use]
#[path = "support/scenario.rs"]
mod scenario;
use bevy::{
    app::AppExit,
    input::InputSystems,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
    time::TimeUpdateStrategy,
};
use mini_metro::{
    application::{
        audio::{AudioCue, AudioTelemetry, SoundQueue},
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
    submitted: u64,
    paused: u64,
    captured: bool,
}
fn main() {
    mini_metro::build_app()
        .add_plugins(scenario::SupportPlugin)
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1. / 60.,
        )))
        .init_resource::<Scenario>()
        .add_systems(PreUpdate, drive.after(InputSystems).run_if(scenario::ready))
        .run();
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
    world.resource_scope(|world, mut flow: Mut<scenario::Flow>| advance_scenario(world, &mut flow));
}

fn advance_scenario(world: &mut World, flow: &mut scenario::Flow) {
    scenario::focus(world);
    let stage = flow.step(&[
        "start audio session",
        "release Left",
        "configure audio journey",
        "mark playing audio",
        "stress voice queue",
        "verify bounded voices",
        "pause through button",
        "release pause button",
        "mute through button",
        "release mute button",
        "verify muted audio",
        "resume through button",
        "release resume button",
        "unmute through key",
        "release unmute key",
        "await resumed submissions",
        "pause through key",
        "release pause key",
        "record silent pause",
        "observe silent pause",
        "resume through key",
        "release resume key",
        "mark resumed audio",
        "await passenger deliveries",
        "return to menu",
        "release menu button",
        "mute in menu",
        "release menu mute",
        "restart muted session",
        "release restart button",
        "capture muted restart",
        "verify audio capture",
    ]);

    assert!(world.resource::<AudioTelemetry>().active_voices <= MAX_VOICES);

    match stage {
        "start audio session" | "restart muted session" => {
            await_click!(flow, world, SessionAction::NewGame)
        }
        "release Left"
        | "release pause button"
        | "release mute button"
        | "release resume button"
        | "release menu button"
        | "release menu mute"
        | "release restart button" => {
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .release(MouseButton::Left);
        }
        "configure audio journey" => {
            await_condition!(
                flow,
                world.resource::<AudioTelemetry>().device_available
                    || std::env::var_os("MINIMETRO_DISABLE_AUDIO").is_some(),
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
        "mark playing audio" => phase("playing"),
        "stress voice queue" => {
            world
                .resource_mut::<SoundQueue>()
                .cues
                .extend((0..32).map(|i| AudioCue::Train(i % 7)));
        }
        "verify bounded voices" => {
            await_condition!(
                flow,
                std::env::var_os("MINIMETRO_DISABLE_AUDIO").is_some()
                    || world.resource::<AudioTelemetry>().evicted > 0
            );
        }
        "pause through button" => await_click!(flow, world, SessionAction::Pause),
        "mute through button" => {
            world.resource_mut::<Scenario>().submitted =
                world.resource::<AudioTelemetry>().submitted;
            await_condition!(
                flow,
                std::env::var_os("MINIMETRO_DISABLE_AUDIO").is_some()
                    || world.resource::<Scenario>().submitted > 0
            );
            await_click!(flow, world, SessionAction::ToggleAudio);
        }
        "verify muted audio" => {
            await_condition!(flow, !world.resource::<AudioSettings>().enabled);
            await_equal!(flow, world.resource::<AudioTelemetry>().active_voices, 0);
            phase("muted");
        }
        "resume through button" => await_click!(flow, world, SessionAction::Resume),
        "unmute through key" => {
            phase("unmute");
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::KeyM);
        }
        "release unmute key" => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::KeyM);
        }
        "await resumed submissions" => {
            await_condition!(
                flow,
                std::env::var_os("MINIMETRO_DISABLE_AUDIO").is_some()
                    || world.resource::<AudioTelemetry>().submitted
                        > world.resource::<Scenario>().submitted
            );
        }
        "pause through key" | "resume through key" => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::Space);
        }
        "release pause key" | "release resume key" => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::Space);
        }
        "record silent pause" => {
            await_equal!(flow, world.resource::<AudioTelemetry>().active_voices, 0);
            world.resource_mut::<Scenario>().paused = world.resource::<AudioTelemetry>().submitted;
            phase("paused");
        }
        "observe silent pause" => {
            await_equal!(
                flow,
                world.resource::<AudioTelemetry>().submitted,
                world.resource::<Scenario>().paused
            );
        }
        "mark resumed audio" => phase("resumed"),
        "await passenger deliveries" => {
            await_condition!(flow, world.resource::<PassengerStats>().delivered >= 6);
        }
        "return to menu" => await_click!(flow, world, SessionAction::Menu),
        "mute in menu" => await_click!(flow, world, SessionAction::ToggleAudio),
        "capture muted restart" => {
            await_condition!(flow, !world.resource::<AudioSettings>().enabled);
            await_equal!(flow, world.resource::<AudioTelemetry>().active_voices, 0);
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
        "verify audio capture" => {
            await_condition!(flow, world.resource::<Scenario>().captured);
            println!(
                "Verified audio device policy, mute button/M, pause silence, deliveries, voice limit and restart preference"
            );
            world.write_message(AppExit::Success);
        }
        _ => return,
    }
    flow.advance();
}

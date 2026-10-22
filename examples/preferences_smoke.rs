//! Run twice with an isolated MINIMETRO_CONFIG_DIR: first `write`, then `read`.
#[path = "support/artifacts.rs"]
mod artifacts;
use bevy::{app::AppExit, prelude::*};
use mini_metro::application::{
    session::SessionAction,
    settings::{Appearance, AudioSettings},
};
#[derive(Resource, Default)]
struct CaptureDone(bool);
fn main() {
    assert!(
        std::env::var_os("MINIMETRO_CONFIG_DIR").is_some(),
        "Use an isolated configuration directory"
    );
    mini_metro::build_app()
        .init_resource::<CaptureDone>()
        .add_plugins(mini_metro::platform::preferences::PreferencesPlugin)
        .add_systems(
            Update,
            drive.after(mini_metro::application::session::SessionActionsSet),
        )
        .run();
}
fn drive(world: &mut World, mut frame: Local<usize>) {
    *frame += 1;
    let writing = std::env::args().any(|argument| argument == "write");
    if *frame == 15 {
        if writing {
            assert!(world.resource::<AudioSettings>().enabled);
            assert!(!world.resource::<Appearance>().night);
            world
                .resource_mut::<mini_metro::game::passengers::PassengerStats>()
                .delivered = 123;
            world.write_message(SessionAction::ToggleAudio);
            world.write_message(SessionAction::ToggleNight);
            world.write_message(SessionAction::ToggleLineColors);
        } else {
            assert!(!world.resource::<AudioSettings>().enabled);
            assert!(world.resource::<Appearance>().night);
            assert!(world.resource::<Appearance>().alternative_lines);
        }
    }
    if *frame == 25 {
        assert_eq!(
            world.resource::<mini_metro::game::records::Records>().best(
                mini_metro::game::maps::CityMap::Procedural,
                mini_metro::game::modes::GameMode::Normal
            ),
            Some(123)
        );
        assert!(
            world
                .query::<&Text2d>()
                .iter(world)
                .any(|text| text.0 == "RECORDE PESSOAL  123")
        );
        world
            .spawn(bevy::render::view::screenshot::Screenshot::primary_window())
            .observe(bevy::render::view::screenshot::save_to_disk(
                artifacts::path("/tmp/mini-metro-record-menu.png"),
            ))
            .observe(
                |_: On<bevy::render::view::screenshot::ScreenshotCaptured>,
                 mut done: ResMut<CaptureDone>| {
                    done.0 = true;
                },
            );
    }
    assert!(*frame < 200, "Screenshot capture timed out");
    if *frame >= 30 && world.resource::<CaptureDone>().0 {
        assert!(!world.resource::<AudioSettings>().enabled);
        assert!(world.resource::<Appearance>().night);
        assert!(world.resource::<Appearance>().alternative_lines);
        println!(
            "Verified {} preferences in a real application process",
            if writing { "saved" } else { "restored" }
        );
        world.write_message(AppExit::Success);
    }
}

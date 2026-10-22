//! Run twice with an isolated MINIMETRO_CONFIG_DIR: first `write`, then `read`.
#[path = "support/artifacts.rs"]
mod artifacts;
#[macro_use]
#[path = "support/scenario.rs"]
mod scenario;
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
        .add_plugins(scenario::SupportPlugin)
        .init_resource::<CaptureDone>()
        .add_plugins(mini_metro::platform::preferences::PreferencesPlugin)
        .add_systems(
            Update,
            drive
                .after(mini_metro::application::session::SessionActionsSet)
                .run_if(scenario::ready),
        )
        .run();
}
fn drive(world: &mut World) {
    world.resource_scope(|world, mut flow: Mut<scenario::Flow>| advance_scenario(world, &mut flow));
}

fn advance_scenario(world: &mut World, flow: &mut scenario::Flow) {
    scenario::focus(world);
    let writing = std::env::args().any(|argument| argument == "write");
    match flow.step(&[
        "apply or inspect preferences",
        "capture restored record menu",
        "await capture completion",
    ]) {
        "apply or inspect preferences" => {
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
        "capture restored record menu" => {
            await_equal!(
                flow,
                world.resource::<mini_metro::game::records::Records>().best(
                    mini_metro::game::maps::CityMap::Procedural,
                    mini_metro::game::modes::GameMode::Normal
                ),
                Some(123)
            );
            await_condition!(
                flow,
                world
                    .query::<&Text2d>()
                    .iter(world)
                    .any(|text| text.0 == "RECORDE PESSOAL  123")
            );
            world
                .spawn(bevy::render::view::screenshot::Screenshot::primary_window())
                .observe(bevy::render::view::screenshot::save_to_disk(
                    artifacts::path("mini-metro-record-menu.png"),
                ))
                .observe(
                    |_: On<bevy::render::view::screenshot::ScreenshotCaptured>,
                     mut done: ResMut<CaptureDone>| {
                        done.0 = true;
                    },
                );
        }
        "await capture completion" => {
            await_condition!(flow, world.resource::<CaptureDone>().0);
            assert!(!world.resource::<AudioSettings>().enabled);
            assert!(world.resource::<Appearance>().night);
            assert!(world.resource::<Appearance>().alternative_lines);
            println!(
                "Verified {} preferences in a real application process",
                if writing { "saved" } else { "restored" }
            );
            world.write_message(AppExit::Success);
        }
        _ => return,
    }
    flow.advance();
}

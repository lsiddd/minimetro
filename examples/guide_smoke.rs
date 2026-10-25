//! Navigate the guide through the rendered buttons and keyboard in a real window.
#[path = "support/artifacts.rs"]
mod artifacts;
#[macro_use]
#[path = "support/scenario.rs"]
mod scenario;
use bevy::{
    app::AppExit,
    prelude::*,
    render::view::screenshot::{Screenshot, save_to_disk},
    time::TimeUpdateStrategy,
};
use mini_metro::{
    application::{guide::Guide, session::SessionAction},
    game::state::{GameClock, GameState},
    presentation::{interaction::UiButton, scene::MapCamera},
};
#[derive(Resource, Default)]
struct Scenario {
    frozen: f64,
}
fn main() {
    mini_metro::build_app()
        .add_plugins(scenario::SupportPlugin)
        .insert_resource(bevy::winit::WinitSettings::continuous())
        .insert_resource(TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_secs_f64(0.05),
        ))
        .init_resource::<Scenario>()
        .add_systems(
            PreUpdate,
            drive
                .after(bevy::input::InputSystems)
                .run_if(scenario::ready),
        )
        .run();
}
fn click(world: &mut World, action: SessionAction) {
    let mut buttons = world.query::<(&UiButton, &GlobalTransform)>();
    let position = buttons
        .iter(world)
        .find(|(button, _)| button.action == action)
        .expect("Visible guide button")
        .1
        .translation();
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
    let (camera, transform) = cameras.single(world).unwrap();
    let screen = camera.world_to_viewport(transform, position).unwrap();
    let mut windows = world.query::<&mut Window>();
    windows
        .single_mut(world)
        .unwrap()
        .set_cursor_position(Some(screen));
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
        "resize window",
        "await compact camera",
        "apply OpenGuide",
        "release Left",
        "capture guide compact",
        "apply GuidePage",
        "release Left (2)",
        "verify state",
        "apply GuidePage (2)",
        "release Left (3)",
        "verify state (2)",
        "apply CloseGuide",
        "release Left (4)",
        "apply NewGame",
        "press KeyH",
        "release Left (5)",
        "verify state (3)",
        "apply GuidePage (3)",
        "release Left (6)",
        "apply GuidePage (4)",
        "release Left (7)",
        "apply GuidePage (5)",
        "release Left (8)",
        "press Escape",
        "release Escape",
        "verify state (4)",
    ]);

    // Release between clicks, allowing Bevy's InputPlugin to clear edge flags.

    match stage {
        "await compact camera" => {
            await_condition!(
                flow,
                world
                    .query_filtered::<&Camera, With<MapCamera>>()
                    .iter(world)
                    .any(|c| c
                        .logical_viewport_size()
                        .is_some_and(|v| v.as_uvec2() == UVec2::new(640, 480)))
            );
        }
        "resize window" => {
            let mut windows = world.query::<&mut Window>();
            windows
                .single_mut(world)
                .unwrap()
                .resolution
                .set(640., 480.);
        }
        "apply OpenGuide" => await_click!(flow, world, SessionAction::OpenGuide),
        "release Left" | "release Left (2)" | "release Left (3)" | "release Left (4)"
        | "release Left (6)" | "release Left (7)" | "release Left (8)" => {
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .release(MouseButton::Left);
        }
        "capture guide compact" => {
            await_equal!(
                flow,
                *world.resource::<State<GameState>>().get(),
                GameState::Guide
            );
            world
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(artifacts::path(
                    "/tmp/mini-metro-guide-compact.png",
                )));
        }
        "apply GuidePage"
        | "apply GuidePage (3)"
        | "apply GuidePage (4)"
        | "apply GuidePage (5)" => await_click!(flow, world, SessionAction::GuidePage(true)),
        "verify state" => await_equal!(flow, world.resource::<Guide>().page, 1),
        "apply GuidePage (2)" => await_click!(flow, world, SessionAction::GuidePage(false)),
        "verify state (2)" => await_equal!(flow, world.resource::<Guide>().page, 0),
        "apply CloseGuide" => await_click!(flow, world, SessionAction::CloseGuide),
        "apply NewGame" => {
            await_equal!(
                flow,
                *world.resource::<State<GameState>>().get(),
                GameState::Menu
            );
            world.write_message(SessionAction::NewGame);
        }
        "press KeyH" => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyH),
        "release Left (5)" => {
            {
                world
                    .resource_mut::<ButtonInput<MouseButton>>()
                    .release(MouseButton::Left);
            }
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::KeyH)
        }
        "verify state (3)" => {
            await_equal!(
                flow,
                *world.resource::<State<GameState>>().get(),
                GameState::Guide
            );
            world.resource_mut::<Scenario>().frozen = world.resource::<GameClock>().elapsed;
        }
        "press Escape" => {
            await_equal!(
                flow,
                world.resource::<GameClock>().elapsed,
                world.resource::<Scenario>().frozen
            );
            await_equal!(flow, world.resource::<Guide>().page, 3);
            world
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(artifacts::path(
                    "/tmp/mini-metro-guide-playing-compact.png",
                )));
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::Escape);
        }
        "release Escape" => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(KeyCode::Escape),
        "verify state (4)" => {
            await_equal!(
                flow,
                *world.resource::<State<GameState>>().get(),
                GameState::Playing
            );
            await_condition!(
                flow,
                world.resource::<GameClock>().elapsed > world.resource::<Scenario>().frozen
            );
            println!(
                "Verified guide menu entry, rendered page navigation, frozen live city, Escape return and resumed clock"
            );
            world.write_message(AppExit::Success);
        }
        _ => return,
    }
    flow.advance();
}

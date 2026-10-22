//! Exercise desktop focus policy with synthetic focus flags in a real window.
#[path = "support/artifacts.rs"]
mod artifacts;
#[macro_use]
#[path = "support/scenario.rs"]
mod scenario;
use bevy::{app::AppExit, prelude::*};
use mini_metro::{
    application::session::SessionAction,
    game::state::{GameClock, GameState},
};
#[derive(Resource, Default)]
struct Scenario {
    frozen: Option<f32>,
    lost_focus: bool,
}
fn main() {
    mini_metro::build_app()
        .add_plugins(scenario::SupportPlugin)
        .add_plugins(mini_metro::platform::focus::FocusPausePlugin)
        .init_resource::<Scenario>()
        .add_systems(
            PreUpdate,
            drive
                .after(bevy::input::InputSystems)
                .run_if(scenario::ready),
        )
        .run();
}
fn drive(world: &mut World) {
    world.resource_scope(|world, mut flow: Mut<scenario::Flow>| advance_scenario(world, &mut flow));
}

fn advance_scenario(world: &mut World, flow: &mut scenario::Flow) {
    let stage = flow.step(&[
        "start session",
        "observe running clock",
        "lose focus",
        "observe paused state",
        "verify focus loss freeze",
        "regain focus",
        "verify focus return preserves pause",
        "press resume key",
        "release resume key",
        "observe resumed clock",
    ]);
    let lost = world.resource::<Scenario>().lost_focus;
    world
        .query::<&mut Window>()
        .single_mut(world)
        .unwrap()
        .bypass_change_detection()
        .focused = !lost;
    match stage {
        "start session" => {
            world.write_message(SessionAction::NewGame);
        }
        "observe running clock" => {
            await_equal!(
                flow,
                *world.resource::<State<GameState>>().get(),
                GameState::Playing
            );
            await_condition!(flow, world.resource::<GameClock>().elapsed > 0.0);
        }
        "lose focus" => {
            world.resource_mut::<Scenario>().lost_focus = true;
        }
        "observe paused state" => {
            await_equal!(
                flow,
                *world.resource::<State<GameState>>().get(),
                GameState::Paused
            );
            world.resource_mut::<Scenario>().frozen = Some(world.resource::<GameClock>().elapsed);
        }
        "verify focus loss freeze" | "verify focus return preserves pause" => {
            assert_eq!(
                *world.resource::<State<GameState>>().get(),
                GameState::Paused
            );
            assert_eq!(
                world.resource::<GameClock>().elapsed,
                world.resource::<Scenario>().frozen.unwrap()
            );
            await_condition!(
                flow,
                world
                    .query::<&Text2d>()
                    .iter(world)
                    .any(|text| text.0 == "PAUSA")
            );
            if !flow.observe_for(
                world.resource::<Time<Real>>().delta(),
                std::time::Duration::from_secs(1),
            ) {
                return;
            }
        }
        "regain focus" => {
            world.resource_mut::<Scenario>().lost_focus = false;
        }
        "press resume key" => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::Space);
        }
        "release resume key" => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::Space);
        }
        "observe resumed clock" => {
            await_equal!(
                flow,
                *world.resource::<State<GameState>>().get(),
                GameState::Playing
            );
            await_condition!(
                flow,
                world.resource::<GameClock>().elapsed
                    > world.resource::<Scenario>().frozen.unwrap()
            );
            println!(
                "Verified focus loss pauses, focus return preserves pause and Space resumes the real window"
            );
            world.write_message(AppExit::Success);
        }
        _ => return,
    }
    flow.advance();
}

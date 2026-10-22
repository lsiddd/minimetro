//! Exercise desktop focus policy with synthetic focus flags in a real window.
use bevy::{app::AppExit, prelude::*};
use mini_metro::{
    application::session::SessionAction,
    game::state::{GameClock, GameState},
};
#[derive(Resource, Default)]
struct Scenario {
    frame: usize,
    frozen: Option<f32>,
}
fn main() {
    mini_metro::build_app()
        .add_plugins(mini_metro::platform::focus::FocusPausePlugin)
        .init_resource::<Scenario>()
        .add_systems(PreUpdate, drive.after(bevy::input::InputSystems))
        .run();
}
fn drive(world: &mut World) {
    world.resource_mut::<Scenario>().frame += 1;
    let frame = world.resource::<Scenario>().frame;
    let mut windows = world.query::<&mut Window>();
    windows.single_mut(world).unwrap().focused = !(50..95).contains(&frame);
    match frame {
        20 => {
            world.write_message(SessionAction::NewGame);
        }
        40 => assert_eq!(
            *world.resource::<State<GameState>>().get(),
            GameState::Playing
        ),
        60 => {
            assert_eq!(
                *world.resource::<State<GameState>>().get(),
                GameState::Paused
            );
            world.resource_mut::<Scenario>().frozen = Some(world.resource::<GameClock>().elapsed);
        }
        90 | 100 => {
            assert_eq!(
                *world.resource::<State<GameState>>().get(),
                GameState::Paused
            );
            assert_eq!(
                world.resource::<GameClock>().elapsed,
                world.resource::<Scenario>().frozen.unwrap()
            );
            assert!(
                world
                    .query::<&Text2d>()
                    .iter(world)
                    .any(|text| text.0 == "PAUSA")
            );
        }
        110 => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Space),
        112 => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(KeyCode::Space),
        140 => {
            assert_eq!(
                *world.resource::<State<GameState>>().get(),
                GameState::Playing
            );
            assert!(
                world.resource::<GameClock>().elapsed
                    > world.resource::<Scenario>().frozen.unwrap()
            );
            println!(
                "Verified synthetic focus loss pauses the real window, focus return preserves pause and Space resumes the clock"
            );
            world.write_message(AppExit::Success);
        }
        _ => {}
    }
}

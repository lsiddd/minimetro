//! Navigate the guide through the rendered buttons and keyboard in a real window.
#[path = "support/artifacts.rs"]
mod artifacts;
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
    frame: usize,
    frozen: f32,
}
fn main() {
    mini_metro::build_app()
        .insert_resource(bevy::winit::WinitSettings::continuous())
        .insert_resource(TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_secs_f64(0.05),
        ))
        .init_resource::<Scenario>()
        .add_systems(PreUpdate, drive.after(bevy::input::InputSystems))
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
    world.resource_mut::<Scenario>().frame += 1;
    let frame = world.resource::<Scenario>().frame;
    // Release between clicks, allowing Bevy's InputPlugin to clear edge flags.
    if matches!(frame, 21 | 41 | 61 | 81 | 101 | 121 | 141 | 161) {
        world
            .resource_mut::<ButtonInput<MouseButton>>()
            .release(MouseButton::Left);
    }
    if frame == 10 {
        let mut windows = world.query::<&mut Window>();
        windows
            .single_mut(world)
            .unwrap()
            .resolution
            .set(640., 480.);
    }
    match frame {
        20 => click(world, SessionAction::OpenGuide),
        30 => {
            assert_eq!(
                *world.resource::<State<GameState>>().get(),
                GameState::Guide
            );
            world
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(artifacts::path(
                    "/tmp/mini-metro-guide-compact.png",
                )));
        }
        40 => click(world, SessionAction::GuidePage(true)),
        50 => assert_eq!(world.resource::<Guide>().page, 1),
        60 => click(world, SessionAction::GuidePage(false)),
        70 => assert_eq!(world.resource::<Guide>().page, 0),
        80 => click(world, SessionAction::CloseGuide),
        90 => {
            assert_eq!(*world.resource::<State<GameState>>().get(), GameState::Menu);
            world.write_message(SessionAction::NewGame);
        }
        100 => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyH),
        101 => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(KeyCode::KeyH),
        110 => {
            assert_eq!(
                *world.resource::<State<GameState>>().get(),
                GameState::Guide
            );
            world.resource_mut::<Scenario>().frozen = world.resource::<GameClock>().elapsed;
        }
        120 | 140 | 160 => click(world, SessionAction::GuidePage(true)),
        180 => {
            assert_eq!(
                world.resource::<GameClock>().elapsed,
                world.resource::<Scenario>().frozen
            );
            assert_eq!(world.resource::<Guide>().page, 3);
            world
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(artifacts::path(
                    "/tmp/mini-metro-guide-playing-compact.png",
                )));
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::Escape);
        }
        182 => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(KeyCode::Escape),
        195 => {
            assert_eq!(
                *world.resource::<State<GameState>>().get(),
                GameState::Playing
            );
            assert!(world.resource::<GameClock>().elapsed > world.resource::<Scenario>().frozen);
            println!(
                "Verified guide menu entry, rendered page navigation, frozen live city, Escape return and resumed clock"
            );
            world.write_message(AppExit::Success);
        }
        _ => {}
    }
}

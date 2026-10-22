//! Real mouse/keyboard checks for permanent routes and rolling stock.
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
};
use mini_metro::{
    application::session::SessionAction,
    game::{
        modes::{GameMode, ModeSelection},
        network::Network,
        passengers::PassengerDemand,
        simulation::Train,
        stations::{Shape, Station},
        terrain::Terrain,
        transfers::PendingTransfer,
    },
    presentation::{
        input::PointerState, interaction::UiButton, scene::MapCamera,
        vehicle_input::VehicleDragState,
    },
};
#[derive(Resource, Default)]
struct Scenario {
    ids: Vec<Entity>,
    train: Option<Entity>,
    captured: bool,
}
fn main() {
    mini_metro::build_app()
        .add_plugins(scenario::SupportPlugin)
        .init_resource::<Scenario>()
        .add_systems(PreUpdate, drive.after(InputSystems).run_if(scenario::ready))
        .run();
}
fn point(world: &mut World, position: Vec2) {
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
    let (camera, transform) = cameras.single(world).unwrap();
    let cursor = camera
        .world_to_viewport(transform, position.extend(0.))
        .unwrap();
    let mut windows = world.query::<&mut Window>();
    let mut window = windows.single_mut(world).unwrap();
    let window = window.bypass_change_detection();
    window.focused = true;
    window.set_cursor_position(Some(cursor));
}
fn click(world: &mut World, action: SessionAction) {
    let mut buttons = world.query::<(&UiButton, &GlobalTransform)>();
    let position = buttons
        .iter(world)
        .find(|(button, _)| button.action == action)
        .unwrap()
        .1
        .translation()
        .truncate();
    point(world, position);
    world
        .resource_mut::<ButtonInput<MouseButton>>()
        .press(MouseButton::Left);
}
fn at_station(world: &mut World, index: usize) {
    let entity = world.resource::<Scenario>().ids[index];
    point(world, world.get::<Station>(entity).unwrap().position);
}
fn press(world: &mut World, index: usize) {
    at_station(world, index);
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
        "apply NextMode",
        "release Left",
        "apply NextMode (2)",
        "release Left (2)",
        "apply NewGame",
        "release Left (3)",
        "configure city",
        "begin drag",
        "aim pointer",
        "release Left (4)",
        "verify state",
        "begin drag (2)",
        "aim pointer (2)",
        "release Left (5)",
        "press Backspace",
        "release Backspace",
        "press Right",
        "release Right",
        "verify state (2)",
        "aim pointer (3)",
        "aim pointer (4)",
        "aim pointer (5)",
        "release Left (6)",
        "verify state (3)",
        "press Left",
        "verify state (4)",
        "release Left (7)",
        "press KeyX",
        "release KeyX",
        "begin drag (3)",
        "aim pointer (6)",
        "release Left (8)",
        "verify state (5)",
        "verify state (6)",
        "release Left (9)",
        "press Space",
        "release Space",
        "press Digit2",
        "release Digit2",
        "begin drag (4)",
        "aim pointer (7)",
        "release Left (10)",
        "apply RecallTrain",
        "verify state (7)",
    ]);

    match stage {
        "apply NextMode" | "apply NextMode (2)" => {
            await_click!(flow, world, SessionAction::NextMode)
        }
        "release Left" | "release Left (2)" | "release Left (3)" | "release Left (4)"
        | "release Left (5)" | "release Left (6)" | "release Left (7)" | "release Left (8)"
        | "release Left (9)" | "release Left (10)" => {
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .release(MouseButton::Left);
        }
        "apply NewGame" => {
            await_equal!(
                flow,
                world.resource::<ModeSelection>().selected,
                GameMode::Extreme
            );
            await_click!(flow, world, SessionAction::NewGame);
        }
        "configure city" => {
            world.resource_mut::<PassengerDemand>().enabled = false;
            let mut old = world.query_filtered::<Entity, Or<(With<Station>, With<Train>)>>();
            let entities = old.iter(world).collect::<Vec<_>>();
            for entity in entities {
                world.despawn(entity);
            }
            *world.resource_mut::<Terrain>() = default();
            let ids = [
                (Shape::Circle, Vec2::new(-240., -80.)),
                (Shape::Triangle, Vec2::new(-60., -80.)),
                (Shape::Square, Vec2::new(140., 80.)),
                (Shape::Circle, Vec2::new(300., 80.)),
            ]
            .map(|(shape, position)| world.spawn(Station { shape, position }).id());
            world.resource_mut::<Scenario>().ids = ids.to_vec();
        }
        "begin drag" => press(world, 0),
        "aim pointer" => at_station(world, 1),
        "verify state" => {
            await_equal!(
                flow,
                world.resource::<Network>().lines[0].stops,
                world.resource::<Scenario>().ids[..2]
            );
            let mut trains = world.query_filtered::<Entity, With<Train>>();
            let Some(train) = trains.iter(world).next() else {
                return;
            };
            world.resource_mut::<Scenario>().train = Some(train);
        }
        "begin drag (2)" => press(world, 1),
        "aim pointer (2)" | "aim pointer (6)" => at_station(world, 0),
        "press Backspace" => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::Backspace);
        }
        "release Backspace" => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::Backspace);
        }
        "press Right" => {
            at_station(world, 1);
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .press(MouseButton::Right);
        }
        "release Right" => {
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .release(MouseButton::Right);
        }
        "verify state (2)" => {
            await_equal!(
                flow,
                world.resource::<Network>().lines[0].stops,
                world.resource::<Scenario>().ids[..2]
            );
            press(world, 1);
        }
        "aim pointer (3)" | "aim pointer (5)" | "aim pointer (7)" => at_station(world, 2),
        "aim pointer (4)" => at_station(world, 3),
        "verify state (3)" => {
            await_equal!(
                flow,
                world.resource::<Network>().lines[0].stops,
                world.resource::<Scenario>().ids[..3]
            );
        }
        "press Left" => {
            let entity = world.resource::<Scenario>().train.unwrap();
            let position = world
                .get::<Transform>(entity)
                .unwrap()
                .translation
                .truncate();
            point(world, position);
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .press(MouseButton::Left);
        }
        "verify state (4)" => {
            await_condition!(flow, world.resource::<VehicleDragState>().drag.is_none());
            point(world, Vec2::new(-225., -265.));
        }
        "press KeyX" => {
            let entity = world.resource::<Scenario>().train.unwrap();
            await_equal!(flow, world.get::<Train>(entity).unwrap().line, 0);
            await_condition!(flow, world.get::<PendingTransfer>(entity).is_none());
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::KeyX);
        }
        "release KeyX" => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::KeyX);
        }
        "begin drag (3)" => press(world, 2),
        "verify state (5)" => {
            await_condition!(flow, world.resource::<Network>().lines[0].closed);
            press(world, 0);
        }
        "verify state (6)" => {
            at_station(world, 3);
            await_condition!(flow, world.resource::<PointerState>().draft.is_none());
        }
        "press Space" => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::Space);
        }
        "release Space" => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::Space);
        }
        "press Digit2" => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::Digit2);
        }
        "release Digit2" => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::Digit2);
        }
        "begin drag (4)" => press(world, 3),
        "apply RecallTrain" => {
            let ids = &world.resource::<Scenario>().ids;
            await_equal!(flow, world.resource::<Network>().lines[0].stops, ids[..3]);
            await_condition!(flow, world.resource::<Network>().lines[0].closed);
            await_equal!(
                flow,
                world.resource::<Network>().lines[1].stops,
                vec![ids[3], ids[2]]
            );
            let entity = world.resource::<Scenario>().train.unwrap();
            await_condition!(flow, world.get::<Train>(entity).is_some());
            await_condition!(
                flow,
                world
                    .get::<mini_metro::game::simulation::RetiringTrain>(entity)
                    .is_none()
            );
            let mut buttons = world.query::<&UiButton>();
            await_condition!(
                flow,
                !buttons
                    .iter(world)
                    .any(|button| button.action == SessionAction::RecallTrain)
            );
            world.spawn(Screenshot::primary_window()).observe(
                |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
                    event
                        .image
                        .clone()
                        .try_into_dynamic()
                        .unwrap()
                        .save(artifacts::path("/tmp/mini-metro-extreme.png"))
                        .unwrap();
                    scenario.captured = true;
                },
            );
        }
        "verify state (7)" => {
            await_condition!(flow, world.resource::<Scenario>().captured);
            println!(
                "Verified Extreme selection, permanent stops/circuits/vehicles, extension undo, and building while paused"
            );
            world.write_message(AppExit::Success);
        }
        _ => return,
    }
    flow.advance();
}

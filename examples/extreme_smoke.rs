//! Real mouse/keyboard checks for permanent routes and rolling stock.
#[path = "support/artifacts.rs"]
mod artifacts;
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
    frame: u32,
    ids: Vec<Entity>,
    train: Option<Entity>,
    captured: bool,
}
fn main() {
    mini_metro::build_app()
        .init_resource::<Scenario>()
        .add_systems(PreUpdate, drive.after(InputSystems))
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
    world.resource_mut::<Scenario>().frame += 1;
    let frame = world.resource::<Scenario>().frame;
    if matches!(frame, 11 | 21 | 31 | 52 | 63 | 84 | 152 | 162 | 172 | 202) {
        world
            .resource_mut::<ButtonInput<MouseButton>>()
            .release(MouseButton::Left);
    }
    match frame {
        10 | 20 => click(world, SessionAction::NextMode),
        30 => {
            assert_eq!(
                world.resource::<ModeSelection>().selected,
                GameMode::Extreme
            );
            click(world, SessionAction::NewGame);
        }
        40 => {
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
        50 => press(world, 0),
        51 => at_station(world, 1),
        60 => {
            assert_eq!(
                world.resource::<Network>().lines[0].stops,
                world.resource::<Scenario>().ids[..2]
            );
            let mut trains = world.query_filtered::<Entity, With<Train>>();
            world.resource_mut::<Scenario>().train = Some(trains.iter(world).next().unwrap());
        }
        61 => press(world, 1),
        62 => at_station(world, 0),
        70 => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::Backspace);
        }
        71 => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::Backspace);
        }
        75 => {
            at_station(world, 1);
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .press(MouseButton::Right);
        }
        76 => {
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .release(MouseButton::Right);
        }
        80 => {
            assert_eq!(
                world.resource::<Network>().lines[0].stops,
                world.resource::<Scenario>().ids[..2]
            );
            press(world, 1);
        }
        81 | 83 => at_station(world, 2),
        82 => at_station(world, 3),
        90 => {
            assert_eq!(
                world.resource::<Network>().lines[0].stops,
                world.resource::<Scenario>().ids[..3]
            );
        }
        150 => {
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
        151 => {
            assert!(world.resource::<VehicleDragState>().drag.is_none());
            point(world, Vec2::new(-225., -265.));
        }
        155 => {
            let entity = world.resource::<Scenario>().train.unwrap();
            assert_eq!(world.get::<Train>(entity).unwrap().line, 0);
            assert!(world.get::<PendingTransfer>(entity).is_none());
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::KeyX);
        }
        156 => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::KeyX);
        }
        160 => press(world, 2),
        161 => at_station(world, 0),
        170 => {
            assert!(world.resource::<Network>().lines[0].closed);
            press(world, 0);
        }
        171 => {
            at_station(world, 3);
            assert!(world.resource::<PointerState>().draft.is_none());
        }
        190 => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::Space);
        }
        191 => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::Space);
        }
        195 => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::Digit2);
        }
        196 => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::Digit2);
        }
        200 => press(world, 3),
        201 => at_station(world, 2),
        220 => {
            let ids = &world.resource::<Scenario>().ids;
            assert_eq!(world.resource::<Network>().lines[0].stops, ids[..3]);
            assert!(world.resource::<Network>().lines[0].closed);
            assert_eq!(
                world.resource::<Network>().lines[1].stops,
                vec![ids[3], ids[2]]
            );
            let entity = world.resource::<Scenario>().train.unwrap();
            assert!(world.get::<Train>(entity).is_some());
            assert!(
                world
                    .get::<mini_metro::game::simulation::RetiringTrain>(entity)
                    .is_none()
            );
            let mut buttons = world.query::<&UiButton>();
            assert!(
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
        250 => {
            assert!(world.resource::<Scenario>().captured);
            println!(
                "Verified Extreme selection, permanent stops/circuits/vehicles, extension undo, and building while paused"
            );
            world.write_message(AppExit::Success);
        }
        _ => {}
    }
}

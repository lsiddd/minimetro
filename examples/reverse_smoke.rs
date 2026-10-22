//! Choose reverse circulation with Shift during a real stock drag onto a loop.
#[path = "support/artifacts.rs"]
mod artifacts;
#[macro_use]
#[path = "support/scenario.rs"]
mod scenario;
use bevy::{
    app::AppExit,
    prelude::*,
    render::view::screenshot::{Screenshot, save_to_disk},
};
use mini_metro::{
    application::session::SessionAction,
    game::{
        network::Network,
        simulation::{RailLeg, Train},
        state::GameState,
        stations::{Shape, Station},
    },
    presentation::{interaction::UiButton, scene::MapCamera},
};
#[derive(Resource, Default)]
struct Scenario {
    first: Option<Entity>,
    rail: Vec2,
}
fn main() {
    mini_metro::build_app()
        .add_plugins(scenario::SupportPlugin)
        .insert_state(GameState::Playing)
        .init_resource::<Scenario>()
        .add_systems(
            PreUpdate,
            drive
                .after(bevy::input::InputSystems)
                .run_if(scenario::ready),
        )
        .run();
}
fn pointer(world: &mut World, point: Vec2) {
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
    let (camera, transform) = cameras.single(world).unwrap();
    let screen = camera
        .world_to_viewport(transform, point.extend(5.))
        .unwrap();
    let mut windows = world.query::<&mut Window>();
    let mut window = windows.single_mut(world).unwrap();
    window.focused = true;
    window.set_cursor_position(Some(screen));
}
fn drive(world: &mut World) {
    world.resource_scope(|world, mut flow: Mut<scenario::Flow>| advance_scenario(world, &mut flow));
}

fn advance_scenario(world: &mut World, flow: &mut scenario::Flow) {
    scenario::focus(world);
    let stage = flow.step(&[
        "configure city",
        "apply fixture change",
        "press Left",
        "press ShiftLeft",
        "verify state",
        "release Left",
        "release ShiftLeft",
        "capture reverse loop",
        "apply fixture change (2)",
    ]);

    match stage {
        "configure city" => {
            for entity in world
                .query_filtered::<Entity, With<Station>>()
                .iter(world)
                .collect::<Vec<_>>()
            {
                world.despawn(entity);
            }
            let ids = [
                (Shape::Circle, Vec2::new(-180., 0.)),
                (Shape::Triangle, Vec2::new(180., 0.)),
                (Shape::Square, Vec2::new(0., 200.)),
            ]
            .map(|(shape, position)| world.spawn(Station { shape, position }).id());
            world
                .resource_mut::<mini_metro::game::passengers::PassengerDemand>()
                .enabled = false;
            let mut network = world.resource_mut::<Network>();
            network.lines[0].stops = ids.to_vec();
            network.lines[0].closed = true;
            let path = mini_metro::game::tracks::path_for(
                world.resource::<Network>(),
                0,
                ids[1],
                ids[2],
                |entity| world.get::<Station>(entity).map(|station| station.position),
            )
            .unwrap();
            world.resource_mut::<Scenario>().rail = path.sample(path.length * 0.5).0;
        }
        "apply fixture change" => {
            let entity = world
                .query_filtered::<Entity, With<Train>>()
                .single(world)
                .unwrap();
            world.resource_mut::<Scenario>().first = Some(entity);
        }
        "press Left" => {
            let position = world
                .query::<(&UiButton, &GlobalTransform)>()
                .iter(world)
                .find(|(button, _)| button.action == SessionAction::DeployTrain)
                .unwrap()
                .1
                .translation()
                .truncate();
            pointer(world, position);
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .press(MouseButton::Left);
        }
        "press ShiftLeft" => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::ShiftLeft);
            pointer(world, world.resource::<Scenario>().rail);
        }
        "verify state" => {
            let target = world
                .resource::<mini_metro::presentation::vehicle_input::VehicleDragState>()
                .drag
                .unwrap()
                .target
                .unwrap();
            let mini_metro::presentation::vehicle_input::VehicleTarget::Rail(placement) = target
            else {
                panic!("Missing reverse preview")
            };
            await_equal!(
                flow,
                placement.direction(world.resource::<Network>()),
                Some(-1)
            );
        }
        "release Left" => world
            .resource_mut::<ButtonInput<MouseButton>>()
            .release(MouseButton::Left),
        "release ShiftLeft" => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(KeyCode::ShiftLeft),
        "capture reverse loop" => {
            let first = world.resource::<Scenario>().first.unwrap();
            let trains = world
                .query::<(Entity, &Train, &RailLeg)>()
                .iter(world)
                .map(|(entity, train, leg)| (entity, train.direction, leg.from, leg.to))
                .collect::<Vec<_>>();
            await_equal!(flow, trains.len(), 2);
            await_equal!(
                flow,
                trains
                    .iter()
                    .find(|(entity, _, _, _)| *entity == first)
                    .unwrap()
                    .1,
                1
            );
            await_equal!(
                flow,
                trains
                    .iter()
                    .find(|(entity, _, _, _)| *entity != first)
                    .unwrap()
                    .1,
                -1
            );
            world
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(artifacts::path(
                    "/tmp/mini-metro-reverse-loop.png",
                )));
        }
        "apply fixture change (2)" => {
            println!(
                "Verified Shift stock drag, reverse preview and two locomotives circulating in opposite directions on a loop"
            );
            world.write_message(AppExit::Success);
        }
        _ => return,
    }
    flow.advance();
}

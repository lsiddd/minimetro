//! Exercises every editor tool through the production mouse/keyboard UI.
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
        creative::{CreativeCommand, CreativeEditor, EditorTool, StationDemand},
        modes::{GameMode, ModeSelection},
        network::Network,
        passengers::{Passenger, PassengerDemand, PassengerStats, StationQueue},
        simulation::Train,
        stations::{Shape, Station},
        terrain::Terrain,
    },
    presentation::{input::PointerState, interaction::UiButton, scene::MapCamera},
};
#[derive(Resource, Default)]
struct Scenario {
    captures: usize,
    origin: Option<Entity>,
    destination: Option<Entity>,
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
    let (camera, global) = cameras.single(world).unwrap();
    let cursor = camera
        .world_to_viewport(global, position.extend(0.))
        .unwrap();
    let mut windows = world.query::<&mut Window>();
    let mut window = windows.single_mut(world).unwrap();
    let window = window.bypass_change_detection();
    window.focused = true;
    window.set_cursor_position(Some(cursor));
}
fn press(world: &mut World, position: Vec2) {
    point(world, position);
    world
        .resource_mut::<ButtonInput<MouseButton>>()
        .press(MouseButton::Left);
}
fn click(world: &mut World, action: SessionAction) {
    let mut buttons = world.query::<(&UiButton, &GlobalTransform)>();
    let position = buttons
        .iter(world)
        .find(|(button, _)| button.action == action)
        .expect("Visible button")
        .1
        .translation()
        .truncate();
    press(world, position);
}
fn capture(world: &mut World, path: &'static str) {
    world.spawn(Screenshot::primary_window()).observe(
        move |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
            event
                .image
                .clone()
                .try_into_dynamic()
                .unwrap()
                .save(artifacts::path(path))
                .unwrap();
            scenario.captures += 1;
        },
    );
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
        "apply NextMode (3)",
        "release Left (3)",
        "apply NewGame",
        "release Left (4)",
        "apply fixture change",
        "press Space",
        "release Space",
        "apply CreativeDemand",
        "release Left (5)",
        "apply CreativeTool",
        "release Left (6)",
        "aim pointer",
        "capture creative preview",
        "begin drag",
        "release Left (7)",
        "apply CreativeShape",
        "release Left (8)",
        "begin drag (2)",
        "release Left (9)",
        "apply CreativeTool (2)",
        "release Left (10)",
        "apply CreativeShape (2)",
        "release Left (11)",
        "begin drag (3)",
        "release Left (12)",
        "verify state",
        "apply CreativeTool (3)",
        "release Left (13)",
        "begin drag (4)",
        "release Left (14)",
        "verify state (2)",
        "apply CreativeTool (4)",
        "release Left (15)",
        "begin drag (5)",
        "release Left (16)",
        "verify state (3)",
        "apply CreativeTool (5)",
        "release Left (17)",
        "apply CreativeTool (6)",
        "release Left (18)",
        "begin drag (6)",
        "release Left (19)",
        "press Escape",
        "release Escape",
        "begin drag (7)",
        "aim pointer (2)",
        "release Left (20)",
        "verify passengers",
        "apply DeployTrain",
        "release Left (21)",
        "apply AttachCarriage",
        "release Left (22)",
        "press KeyI",
        "release KeyI",
        "begin drag (8)",
        "release Left (23)",
        "capture creative",
        "apply CreativeTool (7)",
        "release Left (24)",
        "apply CreativeTool (8)",
        "release Left (25)",
        "apply CreativeTool (9)",
        "release Left (26)",
        "begin drag (9)",
        "release Left (27)",
        "capture creative delete",
        "verify state (4)",
    ]);

    match stage {
        "apply NextMode" | "apply NextMode (2)" | "apply NextMode (3)" => {
            await_click!(flow, world, SessionAction::NextMode)
        }
        "release Left" | "release Left (2)" | "release Left (3)" | "release Left (4)"
        | "release Left (5)" | "release Left (6)" | "release Left (7)" | "release Left (8)"
        | "release Left (9)" | "release Left (10)" | "release Left (11)" | "release Left (12)"
        | "release Left (13)" | "release Left (14)" | "release Left (15)" | "release Left (16)"
        | "release Left (17)" | "release Left (18)" | "release Left (19)" | "release Left (20)"
        | "release Left (21)" | "release Left (22)" | "release Left (23)" | "release Left (24)"
        | "release Left (25)" | "release Left (26)" | "release Left (27)" => {
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .release(MouseButton::Left);
        }
        "apply NewGame" => {
            await_equal!(
                flow,
                world.resource::<ModeSelection>().selected,
                GameMode::Creative
            );
            await_click!(flow, world, SessionAction::NewGame);
        }
        "apply fixture change" => {
            *world.resource_mut::<Terrain>() = default();
            let mut stations = world.query_filtered::<Entity, With<Station>>();
            let ids = stations.iter(world).collect::<Vec<_>>();
            for station in ids {
                world.write_message(CreativeCommand::Delete(station));
            }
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
        "apply CreativeDemand" => await_click!(flow, world, SessionAction::CreativeDemand),
        "apply CreativeTool"
        | "apply CreativeTool (2)"
        | "apply CreativeTool (3)"
        | "apply CreativeTool (4)"
        | "apply CreativeTool (5)"
        | "apply CreativeTool (6)"
        | "apply CreativeTool (7)"
        | "apply CreativeTool (8)"
        | "apply CreativeTool (9)" => await_click!(flow, world, SessionAction::CreativeTool),
        "aim pointer" => point(world, Vec2::new(-150., 0.)),
        "capture creative preview" => capture(world, "/tmp/mini-metro-creative-preview.png"),
        "begin drag" | "begin drag (5)" | "begin drag (7)" | "begin drag (8)"
        | "begin drag (9)" => press(world, Vec2::new(-150., 0.)),
        "apply CreativeShape" | "apply CreativeShape (2)" => {
            await_click!(flow, world, SessionAction::CreativeShape)
        }
        "begin drag (2)" | "begin drag (3)" | "begin drag (4)" | "begin drag (6)" => {
            press(world, Vec2::new(120., 0.))
        }
        "verify state" => {
            let mut stations = world.query::<(Entity, &Station)>();
            let (entity, station) = stations
                .iter(world)
                .find(|(_, station)| station.position.x > 0.)
                .unwrap();
            await_equal!(flow, station.shape, Shape::Square);
            world.resource_mut::<Scenario>().destination = Some(entity);
        }
        "verify state (2)" => {
            let destination = world.resource::<Scenario>().destination.unwrap();
            await_condition!(flow, world.get::<Station>(destination).is_none());
        }
        "verify state (3)" => {
            let mut stations = world.query_filtered::<Entity, With<Station>>();
            let origin = stations.iter(world).next().unwrap();
            await_equal!(
                flow,
                *world.get::<StationDemand>(origin).unwrap(),
                StationDemand::Busy
            );
            world.resource_mut::<Scenario>().origin = Some(origin);
        }
        "press Escape" => {
            await_condition!(flow, !world.resource::<PassengerDemand>().enabled);
            await_equal!(
                flow,
                world.resource::<CreativeEditor>().tool,
                EditorTool::Add
            );
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::Escape);
        }
        "release Escape" => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::Escape);
        }
        "aim pointer (2)" => point(world, Vec2::new(120., 0.)),
        "verify passengers" => {
            await_equal!(flow, world.resource::<Network>().unlocked, 7);
            await_equal!(flow, world.resource::<Network>().lines[0].stops.len(), 2);
            await_condition!(flow, world.resource::<PointerState>().draft.is_none());
            let origin = world.resource::<Scenario>().origin.unwrap();
            world
                .get_mut::<StationQueue>(origin)
                .unwrap()
                .passengers
                .extend([Passenger::new(Shape::Square); 7]);
            world.resource_mut::<PassengerStats>().generated = 7;
        }
        "apply DeployTrain" => await_click!(flow, world, SessionAction::DeployTrain),
        "apply AttachCarriage" => await_click!(flow, world, SessionAction::AttachCarriage),
        "press KeyI" => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::KeyI);
        }
        "release KeyI" => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::KeyI);
        }
        "capture creative" => {
            let origin = world.resource::<Scenario>().origin.unwrap();
            await_condition!(
                flow,
                world
                    .get::<mini_metro::game::interchanges::Interchange>(origin)
                    .is_some()
            );
            let mut trains = world.query::<&Train>();
            await_equal!(flow, trains.iter(world).count(), 1);
            capture(world, "/tmp/mini-metro-creative.png");
        }
        "capture creative delete" => {
            let origin = world.resource::<Scenario>().origin.unwrap();
            await_condition!(flow, world.get::<Station>(origin).is_none());
            let mut stations = world.query::<&StationQueue>();
            await_equal!(
                flow,
                stations
                    .iter(world)
                    .map(|queue| queue.passengers.len())
                    .sum::<usize>(),
                7
            );
            await_equal!(flow, world.resource::<PassengerStats>().delivered, 0);
            let mut trains = world.query::<&Train>();
            await_equal!(flow, trains.iter(world).count(), 0);
            capture(world, "/tmp/mini-metro-creative-delete.png");
        }
        "verify state (4)" => {
            await_equal!(flow, world.resource::<Scenario>().captures, 3);
            println!(
                "Verified Creative selection, all editor tools, placement preview, routes, unlimited stock, integrations and conservative deletion"
            );
            world.write_message(AppExit::Success);
        }
        _ => return,
    }
    flow.advance();
}

//! Clicks mode selection, earns an efficiency reward with actual deliveries,
//! then continues a defeated Normal city without losing its queue.
use crate::artifacts;
use crate::scenario;
use bevy::{
    app::AppExit,
    input::InputSystems,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
    time::TimeUpdateStrategy,
};
use mini_metro::{
    application::session::SessionAction,
    game::{
        fleet::Fleet,
        maps::MapSelection,
        modes::{Efficiency, GameMode, ModeSelection},
        network::Network,
        passengers::{Passenger, PassengerDemand, PassengerStats, StationQueue},
        simulation::Train,
        state::{GameResult, GameState, OVERCROWDING_DEFEAT_SECONDS, Overcrowding},
        stations::{Shape, Station},
        terrain::Terrain,
    },
    presentation::{interaction::UiButton, scene::MapCamera},
};
use std::time::Duration;
#[derive(Resource, Default)]
struct Scenario {
    captures: usize,
    station: Option<Entity>,
}
pub fn scenario_main() {
    mini_metro::build_app()
        .add_plugins(scenario::SupportPlugin)
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            0.25,
        )))
        .init_resource::<Scenario>()
        .add_systems(PreUpdate, drive.after(InputSystems).run_if(scenario::ready))
        .run();
}
fn click(world: &mut World, action: SessionAction) {
    let mut buttons = world.query::<(&UiButton, &GlobalTransform)>();
    let position = buttons
        .iter(world)
        .find(|(button, _)| button.action == action)
        .expect("Visible button")
        .1
        .translation();
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
    let (camera, transform) = cameras.single(world).unwrap();
    let cursor = camera.world_to_viewport(transform, position).unwrap();
    let mut windows = world.query::<&mut Window>();
    let mut window = windows.single_mut(world).unwrap();
    let window = window.bypass_change_detection();
    window.focused = true;
    window.set_cursor_position(Some(cursor));
    world
        .resource_mut::<ButtonInput<MouseButton>>()
        .press(MouseButton::Left);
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
        "capture endless menu",
        "apply NewGame",
        "release Left (2)",
        "apply fixture change",
        "verify deliveries",
        "capture endless upgrade",
        "acknowledge locomotive 1",
        "release receipt 1",
        "apply ChooseUpgrade",
        "release Left (3)",
        "capture endless",
        "apply Menu",
        "release Left (4)",
        "apply NextMode (2)",
        "release Left (5)",
        "apply NextMode (3)",
        "release Left (6)",
        "apply NextMode (4)",
        "release Left (7)",
        "apply NewGame (2)",
        "release Left (8)",
        "verify passengers",
        "capture continue endless",
        "apply ContinueEndless",
        "release Left (9)",
        "verify passengers (2)",
        "verify deliveries (2)",
    ]);

    match stage {
        "apply NextMode" | "apply NextMode (2)" | "apply NextMode (3)" | "apply NextMode (4)" => {
            await_click!(flow, world, SessionAction::NextMode)
        }
        "release receipt 1" | "release Left" | "release Left (2)" | "release Left (3)"
        | "release Left (4)" | "release Left (5)" | "release Left (6)" | "release Left (7)"
        | "release Left (8)" | "release Left (9)" => {
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .release(MouseButton::Left);
        }
        "capture endless menu" => {
            await_equal!(
                flow,
                world.resource::<ModeSelection>().selected,
                GameMode::Endless
            );
            capture(world, "/tmp/mini-metro-endless-menu.png");
        }
        "apply NewGame" | "apply NewGame (2)" => await_click!(flow, world, SessionAction::NewGame),
        "apply fixture change" => {
            world.resource_mut::<PassengerDemand>().enabled = false;
            let mut old = world.query_filtered::<Entity, Or<(With<Station>, With<Train>)>>();
            let entities = old.iter(world).collect::<Vec<_>>();
            for entity in entities {
                world.despawn(entity);
            }
            *world.resource_mut::<Network>() = default();
            *world.resource_mut::<Terrain>() = default();
            let from = world
                .spawn(Station {
                    shape: Shape::Circle,
                    position: Vec2::new(-140., 0.),
                })
                .id();
            let to = world
                .spawn(Station {
                    shape: Shape::Square,
                    position: Vec2::new(140., 0.),
                })
                .id();
            world
                .get_mut::<StationQueue>(from)
                .unwrap()
                .passengers
                .extend([Passenger::new(Shape::Square); 28]);
            world.resource_mut::<PassengerStats>().generated = 28;
            world.resource_mut::<Network>().lines[0].stops = vec![from, to];
            world.resource_mut::<Scenario>().station = Some(from);
        }
        "verify deliveries" => {
            await_equal!(
                flow,
                *world.resource::<State<GameState>>().get(),
                GameState::Upgrade
            );
            await_equal!(flow, world.resource::<PassengerStats>().delivered, 28);
            await_equal!(flow, world.resource::<Efficiency>().rewards, 1);
            await_equal!(flow, world.resource::<Fleet>().locomotives, 4);
            let station = world.resource::<Scenario>().station.unwrap();
            await_equal!(
                flow,
                world.get::<Overcrowding>(station).unwrap().seconds,
                0.
            );
        }
        "acknowledge locomotive 1" => {
            await_click!(flow, world, SessionAction::AcknowledgeLocomotive)
        }
        "capture endless upgrade" => capture(world, "/tmp/mini-metro-endless-upgrade.png"),
        "apply ChooseUpgrade" => await_click!(flow, world, SessionAction::ChooseUpgrade(0)),
        "capture endless" => {
            await_equal!(
                flow,
                *world.resource::<State<GameState>>().get(),
                GameState::Playing
            );
            let mut texts = world.query::<&Text2d>();
            await_condition!(
                flow,
                texts.iter(world).any(|text| text.0 == "EFICIÊNCIA / DIA")
            );
            capture(world, "/tmp/mini-metro-endless.png");
        }
        "apply Menu" => await_click!(flow, world, SessionAction::Menu),
        "verify passengers" => {
            world.resource_mut::<PassengerDemand>().enabled = false;
            await_equal!(
                flow,
                world.resource::<ModeSelection>().active,
                GameMode::Normal
            );
            let mut stations = world.query_filtered::<Entity, With<Station>>();
            let station = stations.iter(world).next().unwrap();
            world.resource_mut::<Scenario>().station = Some(station);
            world
                .get_mut::<StationQueue>(station)
                .unwrap()
                .passengers
                .extend([Passenger::new(Shape::Square); 7]);
            world.resource_mut::<PassengerStats>().generated += 7;
            world.get_mut::<Overcrowding>(station).unwrap().seconds = OVERCROWDING_DEFEAT_SECONDS;
        }
        "capture continue endless" => {
            await_equal!(
                flow,
                *world.resource::<State<GameState>>().get(),
                GameState::GameOver
            );
            capture(world, "/tmp/mini-metro-continue-endless.png");
        }
        "apply ContinueEndless" => await_click!(flow, world, SessionAction::ContinueEndless),
        "verify passengers (2)" => {
            await_equal!(
                flow,
                *world.resource::<State<GameState>>().get(),
                GameState::Playing
            );
            await_equal!(
                flow,
                world.resource::<ModeSelection>().active,
                GameMode::Endless
            );
            await_condition!(flow, world.resource::<GameResult>().station.is_none());
            let station = world.resource::<Scenario>().station.unwrap();
            await_equal!(
                flow,
                world.get::<StationQueue>(station).unwrap().passengers.len(),
                7
            );
            await_equal!(
                flow,
                world.get::<Overcrowding>(station).unwrap().seconds,
                0.
            );
            await_equal!(
                flow,
                world.resource::<MapSelection>().active,
                world.resource::<MapSelection>().selected
            );
        }
        "verify deliveries (2)" => {
            await_equal!(flow, world.resource::<Scenario>().captures, 4);
            println!(
                "Verified Endless menu, 28 delivered passengers, efficiency upgrade, HUD and continuing after defeat"
            );
            world.write_message(AppExit::Success);
        }
        _ => return,
    }
    flow.advance();
}

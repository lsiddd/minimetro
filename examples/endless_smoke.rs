//! Clicks mode selection, earns an efficiency reward with actual deliveries,
//! then continues a defeated Normal city without losing its queue.
#[path = "support/artifacts.rs"]
mod artifacts;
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
    frame: u32,
    captures: usize,
    station: Option<Entity>,
}
fn main() {
    mini_metro::build_app()
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            0.25,
        )))
        .init_resource::<Scenario>()
        .add_systems(PreUpdate, drive.after(InputSystems))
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
    world.resource_mut::<Scenario>().frame += 1;
    let frame = world.resource::<Scenario>().frame;
    if matches!(frame, 11 | 31 | 281 | 321 | 331 | 335 | 339 | 341 | 381) {
        world
            .resource_mut::<ButtonInput<MouseButton>>()
            .release(MouseButton::Left);
    }
    match frame {
        10 => click(world, SessionAction::NextMode),
        20 => {
            assert_eq!(
                world.resource::<ModeSelection>().selected,
                GameMode::Endless
            );
            capture(world, "/tmp/mini-metro-endless-menu.png");
        }
        30 => click(world, SessionAction::NewGame),
        40 => {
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
        260 => {
            assert_eq!(
                *world.resource::<State<GameState>>().get(),
                GameState::Upgrade
            );
            assert_eq!(world.resource::<PassengerStats>().delivered, 28);
            assert_eq!(world.resource::<Efficiency>().rewards, 1);
            assert_eq!(world.resource::<Fleet>().locomotives, 4);
            let station = world.resource::<Scenario>().station.unwrap();
            assert_eq!(world.get::<Overcrowding>(station).unwrap().seconds, 0.);
        }
        270 => capture(world, "/tmp/mini-metro-endless-upgrade.png"),
        280 => click(world, SessionAction::ChooseUpgrade(0)),
        300 => {
            assert_eq!(
                *world.resource::<State<GameState>>().get(),
                GameState::Playing
            );
            let mut texts = world.query::<&Text2d>();
            assert!(texts.iter(world).any(|text| text.0 == "EFICIÊNCIA / DIA"));
            capture(world, "/tmp/mini-metro-endless.png");
        }
        320 => click(world, SessionAction::Menu),
        330 => click(world, SessionAction::NextMode),
        334 => click(world, SessionAction::NextMode),
        338 => click(world, SessionAction::NextMode),
        340 => click(world, SessionAction::NewGame),
        350 => {
            world.resource_mut::<PassengerDemand>().enabled = false;
            assert_eq!(world.resource::<ModeSelection>().active, GameMode::Normal);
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
        365 => {
            assert_eq!(
                *world.resource::<State<GameState>>().get(),
                GameState::GameOver
            );
            capture(world, "/tmp/mini-metro-continue-endless.png");
        }
        380 => click(world, SessionAction::ContinueEndless),
        400 => {
            assert_eq!(
                *world.resource::<State<GameState>>().get(),
                GameState::Playing
            );
            assert_eq!(world.resource::<ModeSelection>().active, GameMode::Endless);
            assert!(world.resource::<GameResult>().station.is_none());
            let station = world.resource::<Scenario>().station.unwrap();
            assert_eq!(
                world.get::<StationQueue>(station).unwrap().passengers.len(),
                7
            );
            assert_eq!(world.get::<Overcrowding>(station).unwrap().seconds, 0.);
            assert_eq!(
                world.resource::<MapSelection>().active,
                world.resource::<MapSelection>().selected
            );
        }
        430 => {
            assert_eq!(world.resource::<Scenario>().captures, 4);
            println!(
                "Verified Endless menu, 28 delivered passengers, efficiency upgrade, HUD and continuing after defeat"
            );
            world.write_message(AppExit::Success);
        }
        _ => {}
    }
}

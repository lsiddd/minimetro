//! Exercises every editor tool through the production mouse/keyboard UI.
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
    frame: u32,
    captures: usize,
    origin: Option<Entity>,
    destination: Option<Entity>,
}
fn main() {
    mini_metro::build_app()
        .init_resource::<Scenario>()
        .add_systems(PreUpdate, drive.after(InputSystems))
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
    world.resource_mut::<Scenario>().frame += 1;
    let frame = world.resource::<Scenario>().frame;
    if matches!(
        frame,
        11 | 21
            | 31
            | 41
            | 61
            | 71
            | 91
            | 101
            | 111
            | 121
            | 131
            | 141
            | 151
            | 161
            | 171
            | 181
            | 191
            | 201
            | 211
            | 232
            | 241
            | 251
            | 271
            | 281
            | 291
            | 301
            | 311
    ) {
        world
            .resource_mut::<ButtonInput<MouseButton>>()
            .release(MouseButton::Left);
    }
    match frame {
        10 | 20 | 30 => click(world, SessionAction::NextMode),
        40 => {
            assert_eq!(
                world.resource::<ModeSelection>().selected,
                GameMode::Creative
            );
            click(world, SessionAction::NewGame);
        }
        50 => {
            *world.resource_mut::<Terrain>() = default();
            let mut stations = world.query_filtered::<Entity, With<Station>>();
            let ids = stations.iter(world).collect::<Vec<_>>();
            for station in ids {
                world.write_message(CreativeCommand::Delete(station));
            }
        }
        55 => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::Space);
        }
        56 => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::Space);
        }
        60 => click(world, SessionAction::CreativeDemand),
        70 | 120 | 150 | 170 | 190 | 200 | 280 | 290 | 300 => {
            click(world, SessionAction::CreativeTool)
        }
        80 => point(world, Vec2::new(-150., 0.)),
        85 => capture(world, "/tmp/mini-metro-creative-preview.png"),
        90 => press(world, Vec2::new(-150., 0.)),
        100 | 130 => click(world, SessionAction::CreativeShape),
        110 => press(world, Vec2::new(120., 0.)),
        140 | 160 => press(world, Vec2::new(120., 0.)),
        145 => {
            let mut stations = world.query::<(Entity, &Station)>();
            let (entity, station) = stations
                .iter(world)
                .find(|(_, station)| station.position.x > 0.)
                .unwrap();
            assert_eq!(station.shape, Shape::Square);
            world.resource_mut::<Scenario>().destination = Some(entity);
        }
        165 => {
            let destination = world.resource::<Scenario>().destination.unwrap();
            assert!(world.get::<Station>(destination).is_none());
        }
        180 => press(world, Vec2::new(-150., 0.)),
        185 => {
            let mut stations = world.query_filtered::<Entity, With<Station>>();
            let origin = stations.iter(world).next().unwrap();
            assert_eq!(
                *world.get::<StationDemand>(origin).unwrap(),
                StationDemand::Busy
            );
            world.resource_mut::<Scenario>().origin = Some(origin);
        }
        210 => press(world, Vec2::new(120., 0.)),
        220 => {
            assert!(!world.resource::<PassengerDemand>().enabled);
            assert_eq!(world.resource::<CreativeEditor>().tool, EditorTool::Add);
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::Escape);
        }
        221 => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::Escape);
        }
        230 => press(world, Vec2::new(-150., 0.)),
        231 => point(world, Vec2::new(120., 0.)),
        235 => {
            assert_eq!(world.resource::<Network>().unlocked, 7);
            assert_eq!(world.resource::<Network>().lines[0].stops.len(), 2);
            assert!(world.resource::<PointerState>().draft.is_none());
            let origin = world.resource::<Scenario>().origin.unwrap();
            world
                .get_mut::<StationQueue>(origin)
                .unwrap()
                .passengers
                .extend([Passenger::new(Shape::Square); 7]);
            world.resource_mut::<PassengerStats>().generated = 7;
        }
        240 => click(world, SessionAction::DeployTrain),
        250 => click(world, SessionAction::AttachCarriage),
        260 => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::KeyI);
        }
        261 => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::KeyI);
        }
        270 => press(world, Vec2::new(-150., 0.)),
        275 => {
            let origin = world.resource::<Scenario>().origin.unwrap();
            assert!(
                world
                    .get::<mini_metro::game::interchanges::Interchange>(origin)
                    .is_some()
            );
            let mut trains = world.query::<&Train>();
            assert_eq!(trains.iter(world).count(), 1);
            capture(world, "/tmp/mini-metro-creative.png");
        }
        310 => press(world, Vec2::new(-150., 0.)),
        325 => {
            let origin = world.resource::<Scenario>().origin.unwrap();
            assert!(world.get::<Station>(origin).is_none());
            let mut stations = world.query::<&StationQueue>();
            assert_eq!(
                stations
                    .iter(world)
                    .map(|queue| queue.passengers.len())
                    .sum::<usize>(),
                7
            );
            assert_eq!(world.resource::<PassengerStats>().delivered, 0);
            let mut trains = world.query::<&Train>();
            assert_eq!(trains.iter(world).count(), 0);
            capture(world, "/tmp/mini-metro-creative-delete.png");
        }
        350 => {
            assert_eq!(world.resource::<Scenario>().captures, 3);
            println!(
                "Verified Creative selection, all editor tools, placement preview, routes, unlimited stock, integrations and conservative deletion"
            );
            world.write_message(AppExit::Success);
        }
        _ => {}
    }
}

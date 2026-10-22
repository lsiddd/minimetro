//! Two native processes: create/close a run, then inspect Continue and resume it.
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
        fleet::{Fleet, FleetCommand, RollingStock, TrainTrail},
        interchanges::{Interchange, InterchangeStock},
        maps::{CityMap, MapSelection},
        modes::{GameMode, ModeSelection},
        network::Network,
        passengers::{Onboard, Passenger, PassengerDemand, PassengerStats, StationQueue},
        simulation::{RailLeg, Train},
        state::{GameClock, GameState, SessionStatus},
        stations::{Shape, Station},
    },
    platform::persistence::SessionPersistencePlugin,
    presentation::{interaction::UiButton, timelapse::Timelapse},
};
use std::{path::PathBuf, time::Duration};
#[derive(Resource, Default)]
struct Scenario {
    captures: usize,
    loaded_clock: f32,
}
fn main() {
    let directory = PathBuf::from(
        std::env::var_os("MINIMETRO_CONFIG_DIR").expect("Use an isolated MINIMETRO_CONFIG_DIR"),
    );
    assert!(
        std::env::args().any(|arg| arg == "write" || arg == "read"),
        "Choose write or read"
    );
    mini_metro::build_app()
        .add_plugins(SessionPersistencePlugin::at(directory.join("session.ron")))
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1. / 60.,
        )))
        .init_resource::<Scenario>()
        .add_systems(PreUpdate, keyboard.after(InputSystems))
        .add_systems(
            Update,
            drive.after(mini_metro::application::session::SessionActionsSet),
        )
        .run();
}
fn keyboard(mut keys: ResMut<ButtonInput<KeyCode>>, mut frame: Local<usize>) {
    *frame += 1;
    if std::env::args().any(|arg| arg == "read") {
        if *frame == 45 {
            keys.press(KeyCode::Enter);
        }
        if *frame == 46 {
            keys.release(KeyCode::Enter);
        }
    }
}
fn screenshot(world: &mut World, path: &'static str) {
    world
        .spawn(Screenshot::primary_window())
        .observe(bevy::render::view::screenshot::save_to_disk(
            artifacts::path(path),
        ))
        .observe(
            |_: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| scenario.captures += 1,
        );
}
fn fingerprint(world: &mut World) -> String {
    let mut stations = world
        .query::<(Entity, &Station)>()
        .iter(world)
        .map(|(id, s)| (id, s.shape, s.position))
        .collect::<Vec<_>>();
    stations.sort_by(|a, b| a.2.x.total_cmp(&b.2.x).then(a.2.y.total_cmp(&b.2.y)));
    let station_index = |id: &Entity| stations.iter().position(|s| s.0 == *id).unwrap();
    let mut trains = world
        .query::<(Entity, &Train)>()
        .iter(world)
        .map(|(id, t)| (id, t.line, t.distance))
        .collect::<Vec<_>>();
    trains.sort_by(|a, b| a.1.cmp(&b.1).then(a.2.total_cmp(&b.2)));
    let passenger = |p: &Passenger| {
        format!(
            "{:?}/{}/{}/{}/{:?}",
            p.destination,
            p.distance.to_bits(),
            p.waiting.to_bits(),
            p.transfers,
            p.last_train.map(|id| trains.iter().position(|t| t.0 == id))
        )
    };
    let stats = world.resource::<PassengerStats>();
    let mut rows = vec![format!(
        "clock={} stats={stats:?} map={:?} mode={:?} fleet={}/{} frames={}",
        world.resource::<GameClock>().elapsed.to_bits(),
        world.resource::<MapSelection>().active,
        world.resource::<ModeSelection>().active,
        world.resource::<Fleet>().locomotives,
        world.resource::<Fleet>().carriages,
        world.resource::<Timelapse>().frame_count()
    )];
    for (id, shape, position) in &stations {
        let queue = world.get::<StationQueue>(*id).unwrap();
        rows.push(format!(
            "{shape:?} {position:?} capacity={} interchange={} {:?}",
            queue.capacity,
            world.get::<Interchange>(*id).is_some(),
            queue.passengers.iter().map(passenger).collect::<Vec<_>>()
        ));
    }
    for line in &world.resource::<Network>().lines {
        rows.push(format!(
            "line {:?} closed={}",
            line.stops.iter().map(station_index).collect::<Vec<_>>(),
            line.closed
        ));
    }
    for (id, _, _) in &trains {
        let train = world.get::<Train>(*id).unwrap();
        let leg = world.get::<RailLeg>(*id).unwrap();
        let trail = world.get::<TrainTrail>(*id).unwrap();
        rows.push(format!(
            "{train:?} cars={} leg={}/{} {:?} tail={:?} riders={:?}",
            world.get::<RollingStock>(*id).unwrap().carriages,
            station_index(&leg.from),
            station_index(&leg.to),
            leg.path.points,
            trail.pose(31., Vec2::ZERO, 0.),
            world
                .get::<Onboard>(*id)
                .unwrap()
                .passengers
                .iter()
                .map(passenger)
                .collect::<Vec<_>>()
        ));
    }
    rows.join("\n")
}
fn drive(world: &mut World, mut frame: Local<usize>) {
    *frame += 1;
    let writing = std::env::args().any(|arg| arg == "write");
    let directory = PathBuf::from(std::env::var_os("MINIMETRO_CONFIG_DIR").unwrap());
    if writing {
        if *frame == 10 {
            assert!(
                !world.resource::<SessionStatus>().started,
                "Use an empty test directory"
            );
            world.resource_mut::<MapSelection>().selected = CityMap::London;
            world.resource_mut::<ModeSelection>().selected = GameMode::Endless;
            world.write_message(SessionAction::NewGame);
        }
        if *frame == 15 {
            let mut nodes = world
                .query::<(Entity, &Station)>()
                .iter(world)
                .map(|(id, s)| (id, s.shape))
                .collect::<Vec<_>>();
            nodes.sort_by_key(|(_, shape)| *shape as u8);
            let ids = nodes.iter().map(|n| n.0).collect::<Vec<_>>();
            world.resource_mut::<Network>().lines[0].stops = ids.clone();
            world.resource_mut::<Network>().lines[1].stops = vec![ids[0], ids[2]];
            world.resource_mut::<Fleet>().carriages = 1;
            world.entity_mut(ids[0]).insert(Interchange);
            world.get_mut::<StationQueue>(ids[0]).unwrap().capacity = 18;
            world.resource_mut::<InterchangeStock>().total = 1;
            world.resource_mut::<PassengerDemand>().enabled = false;
            for _ in 0..8 {
                world
                    .get_mut::<StationQueue>(ids[0])
                    .unwrap()
                    .passengers
                    .push_back(Passenger::new(Shape::Square));
            }
            world.resource_mut::<PassengerStats>().generated = 8;
        }
        if *frame == 25 {
            world.write_message(FleetCommand::Attach(0));
        }
        if *frame == 100 {
            world.write_message(SessionAction::Pause);
        }
        if *frame == 130 {
            assert_eq!(
                *world.resource::<State<GameState>>().get(),
                GameState::Paused
            );
            assert!(world.resource::<Timelapse>().frame_count() > 0);
            assert_eq!(world.query::<&Train>().iter(world).count(), 2);
            assert_eq!(
                world
                    .query::<&RollingStock>()
                    .iter(world)
                    .map(|s| s.carriages)
                    .sum::<usize>(),
                1
            );
            std::fs::write(directory.join("expected.txt"), fingerprint(world)).unwrap();
            println!(
                "Verified native session saved with moving trains, passengers, carriage, interchange and GIF history"
            );
            world.write_message(AppExit::Success);
        }
    } else {
        if *frame == 20 {
            assert!(world.resource::<SessionStatus>().started);
            assert_eq!(*world.resource::<State<GameState>>().get(), GameState::Menu);
            assert_eq!(
                fingerprint(world),
                std::fs::read_to_string(directory.join("expected.txt")).unwrap()
            );
            assert!(
                world
                    .query::<&UiButton>()
                    .iter(world)
                    .any(|button| button.action == SessionAction::Resume)
            );
            world.resource_mut::<Scenario>().loaded_clock = world.resource::<GameClock>().elapsed;
            screenshot(world, "/tmp/mini-metro-resume-menu.png");
        }
        if *frame == 80 {
            assert_eq!(
                *world.resource::<State<GameState>>().get(),
                GameState::Playing
            );
            assert!(
                world.resource::<GameClock>().elapsed > world.resource::<Scenario>().loaded_clock
            );
            let waiting = world
                .query::<&StationQueue>()
                .iter(world)
                .map(|q| q.passengers.len())
                .sum::<usize>();
            let riding = world
                .query::<&Onboard>()
                .iter(world)
                .map(|q| q.passengers.len())
                .sum::<usize>();
            assert_eq!(
                waiting + riding + world.resource::<PassengerStats>().delivered as usize,
                8
            );
            screenshot(world, "/tmp/mini-metro-resume-playing.png");
        }
        if *frame > 100 && world.resource::<Scenario>().captures == 2 {
            println!(
                "Verified native Continue restores exact simulation data in another process and resumes via Enter"
            );
            world.write_message(AppExit::Success);
        }
    }
    assert!(*frame < 300, "Native resume scenario timed out");
}

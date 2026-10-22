//! Two native processes: create/close a run, then inspect Continue and resume it.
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
        .add_plugins(scenario::SupportPlugin)
        .add_plugins(SessionPersistencePlugin::at(directory.join("session.ron")))
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1. / 60.,
        )))
        .init_resource::<Scenario>()
        .add_systems(PreUpdate, drive.after(InputSystems).run_if(scenario::ready))
        .run();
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
fn drive(world: &mut World) {
    world.resource_scope(|world, mut flow: Mut<scenario::Flow>| advance_scenario(world, &mut flow));
}

fn advance_scenario(world: &mut World, flow: &mut scenario::Flow) {
    scenario::focus(world);
    let writing = std::env::args().any(|arg| arg == "write");
    let directory = PathBuf::from(std::env::var_os("MINIMETRO_CONFIG_DIR").unwrap());
    let state = *world.resource::<State<GameState>>().get();
    let stages: &[&str] = if writing {
        &[
            "start London Endless",
            "configure journey",
            "attach carriage",
            "await moving recorded session",
            "pause session",
            "verify saved session",
        ]
    } else {
        &[
            "inspect restored menu",
            "press Continue",
            "release Continue",
            "capture resumed session",
            "await screenshots",
        ]
    };
    match flow.step(stages) {
        "start London Endless" => {
            assert!(
                !world.resource::<SessionStatus>().started,
                "Use an empty test directory"
            );
            world.resource_mut::<MapSelection>().selected = CityMap::London;
            world.resource_mut::<ModeSelection>().selected = GameMode::Endless;
            world.write_message(SessionAction::NewGame);
        }
        "configure journey" => {
            await_equal!(flow, state, GameState::Playing);
            let mut nodes = world
                .query::<(Entity, &Station)>()
                .iter(world)
                .map(|(id, s)| (id, s.shape))
                .collect::<Vec<_>>();
            await_equal!(flow, nodes.len(), 3);
            nodes.sort_by_key(|(_, shape)| *shape as u8);
            let ids = nodes.iter().map(|n| n.0).collect::<Vec<_>>();
            world.resource_mut::<Network>().lines[0].stops = ids.clone();
            world.resource_mut::<Network>().lines[1].stops = vec![ids[0], ids[2]];
            world.resource_mut::<Fleet>().carriages = 1;
            world.entity_mut(ids[0]).insert(Interchange);
            world.get_mut::<StationQueue>(ids[0]).unwrap().capacity = 18;
            world.resource_mut::<InterchangeStock>().total = 1;
            world.resource_mut::<PassengerDemand>().enabled = false;
            world
                .get_mut::<StationQueue>(ids[0])
                .unwrap()
                .passengers
                .extend([Passenger::new(Shape::Square); 8]);
            world.resource_mut::<PassengerStats>().generated = 8;
        }
        "attach carriage" => {
            await_equal!(flow, world.query::<&Train>().iter(world).count(), 2);
            world.write_message(FleetCommand::Attach(0));
        }
        "await moving recorded session" => {
            await_equal!(
                flow,
                world
                    .query::<&RollingStock>()
                    .iter(world)
                    .map(|s| s.carriages)
                    .sum::<usize>(),
                1
            );
            await_condition!(flow, world.resource::<Timelapse>().frame_count() > 0);
            await_condition!(
                flow,
                world
                    .query::<&Train>()
                    .iter(world)
                    .any(|t| t.distance > 10.0)
            );
        }
        "pause session" => {
            world.write_message(SessionAction::Pause);
        }
        "verify saved session" => {
            await_equal!(flow, state, GameState::Paused);
            await_equal!(flow, world.resource::<Timelapse>().pending_work(), 0);
            await_condition!(flow, directory.join("session.ron").is_file());
            // Compare the actual adapter output, not only the in-memory snapshot.
            let bytes = std::fs::read(directory.join("session.ron")).unwrap();
            await_condition!(flow, !bytes.is_empty());
            std::fs::write(directory.join("expected.txt"), fingerprint(world)).unwrap();
            println!(
                "Verified native session saved with moving trains, passengers, carriage, interchange and GIF history"
            );
            world.write_message(AppExit::Success);
        }
        "inspect restored menu" => {
            await_condition!(flow, world.resource::<SessionStatus>().started);
            await_equal!(flow, state, GameState::Menu);
            await_condition!(
                flow,
                world
                    .query::<&UiButton>()
                    .iter(world)
                    .any(|b| b.action == SessionAction::Resume)
            );
            assert_eq!(
                fingerprint(world),
                std::fs::read_to_string(directory.join("expected.txt")).unwrap()
            );
            world.resource_mut::<Scenario>().loaded_clock = world.resource::<GameClock>().elapsed;
            screenshot(world, "mini-metro-resume-menu.png");
        }
        "press Continue" => {
            await_equal!(flow, world.resource::<Scenario>().captures, 1);
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::Enter);
        }
        "release Continue" => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::Enter);
        }
        "capture resumed session" => {
            await_equal!(flow, state, GameState::Playing);
            await_condition!(
                flow,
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
            screenshot(world, "mini-metro-resume-playing.png");
        }
        "await screenshots" => {
            await_equal!(flow, world.resource::<Scenario>().captures, 2);
            println!(
                "Verified native Continue restores exact simulation data in another process and resumes via Enter"
            );
            world.write_message(AppExit::Success);
        }
        _ => return,
    }
    flow.advance();
}

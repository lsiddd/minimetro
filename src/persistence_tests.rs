//! Save files cross real app/world boundaries; IDs and presentation cannot be reused.
use super::*;
use crate::{
    fleet::{Fleet, FleetPlugin, RollingStock, TrainTrail},
    geometry::TrackPath,
    interchanges::Interchange,
    network::Network,
    passengers::{
        Onboard, Passenger, PassengerDemand, PassengerStats, PassengersPlugin, StationQueue,
    },
    progression::{Upgrade, WeeklyProgress},
    simulation::{RailLeg, SimulationPlugin, Train},
    state::{GameState, GameStatePlugin, Overcrowding},
    stations::{CityGenerator, Shape, Station, StationsPlugin},
    terrain::Terrain,
    transfers::{PendingTransfer, TransfersPlugin},
};
use bevy::{state::app::StatesPlugin, time::TimeUpdateStrategy};
use std::{path::Path, time::Duration};

fn fixture() -> App {
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        StatesPlugin,
        bevy::input::InputPlugin,
        GameStatePlugin,
        StationsPlugin,
        SimulationPlugin,
        PassengersPlugin,
        crate::session::SessionPlugin,
        FleetPlugin,
        crate::progression::ProgressionPlugin,
        crate::interchanges::InterchangesPlugin,
        TransfersPlugin,
        crate::statistics::StatisticsPlugin,
    ))
    .init_resource::<Network>()
    .init_resource::<crate::input::PointerState>()
    .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
        1. / 60.,
    )))
    .insert_resource(CityGenerator::seeded(42))
    .insert_resource(PassengerDemand::seeded(73))
    .insert_resource(WeeklyProgress::seeded(19));
    app
}
fn directory(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("minimetro-save-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&path);
    path
}
fn write(world: &mut World, path: &Path) {
    let snapshot = Snapshot::capture(world);
    assert!(file::write(path, &snapshot, &Arc::default(), 0).unwrap());
}
fn run(app: &mut App, frames: usize) {
    for _ in 0..frames {
        app.update();
    }
}
fn action(app: &mut App, action: SessionAction) {
    app.world_mut().write_message(action);
    run(app, 2);
}
fn population(world: &mut World) -> usize {
    world
        .query::<&StationQueue>()
        .iter(world)
        .map(|q| q.passengers.len())
        .sum::<usize>()
        + world
            .query::<&Onboard>()
            .iter(world)
            .map(|q| q.passengers.len())
            .sum::<usize>()
        + world
            .resource::<crate::creative::CreativeEditor>()
            .displaced
            .len()
}

#[test]
fn invalid_demand_phases_cannot_replace_a_valid_save() {
    let directory = directory("demand-phase");
    let path = directory.join("session.ron");
    let mut app = fixture();
    app.update();
    write(app.world_mut(), &path);
    let before = std::fs::read(&path).unwrap();
    let world = app.world_mut();
    let station = world
        .query_filtered::<Entity, With<Station>>()
        .iter(world)
        .next()
        .unwrap();
    for phase in [1., 1000., f32::MAX, f32::NAN, -0.01] {
        world
            .resource_mut::<PassengerDemand>()
            .clocks
            .insert((station, Shape::Square), phase);
        let snapshot = Snapshot::capture(world);
        assert!(
            file::write(&path, &snapshot, &Arc::default(), 0).is_err(),
            "Invalid phase {phase} was saved"
        );
        assert_eq!(std::fs::read(&path).unwrap(), before);
    }
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn a_second_world_restores_occupied_old_rails_trails_riders_and_pending_transfers() {
    let directory = directory("roundtrip");
    let path = directory.join("session.ron");
    let mut first = fixture();
    first.update();
    let world = first.world_mut();
    let old = world
        .query_filtered::<Entity, With<Station>>()
        .iter(world)
        .collect::<Vec<_>>();
    for id in old {
        world.despawn(id);
    }
    let stations = [
        (Shape::Circle, Vec2::new(-150., 0.)),
        (Shape::Triangle, Vec2::ZERO),
        (Shape::Square, Vec2::new(150., 0.)),
        (Shape::Star, Vec2::new(0., 160.)),
    ]
    .map(|(shape, position)| world.spawn(Station { shape, position }).id());
    world.entity_mut(stations[0]).insert(Interchange);
    world.get_mut::<StationQueue>(stations[0]).unwrap().capacity = 18;
    world.get_mut::<Overcrowding>(stations[0]).unwrap().seconds = 46.25;
    world.resource_mut::<Network>().lines[0].stops = stations[..3].to_vec();
    world.resource_mut::<Network>().lines[1].stops = vec![stations[1], stations[3]];
    world.resource_mut::<PassengerDemand>().enabled = false;
    world.resource_mut::<Terrain>().river = None;
    world.resource_mut::<Fleet>().carriages = 1;
    world.resource_mut::<Fleet>().serviced.extend([0, 1]);
    let old_path = TrackPath::from_points(vec![
        Vec2::new(-150., 0.),
        Vec2::new(-80., -60.),
        Vec2::ZERO,
    ]);
    let mut trail = TrainTrail::default();
    for step in 0..=70 {
        let (p, a) = old_path.sample(step as f32);
        trail.record(if step == 0 { 0. } else { 1. }, p, a);
    }
    let train = world
        .spawn((
            Train {
                line: 0,
                distance: 70.,
                direction: 1,
                dwell: 0.,
            },
            RailLeg {
                from: stations[0],
                to: stations[1],
                path: old_path.clone(),
            },
            RollingStock { carriages: 1 },
            Onboard {
                capacity: 12,
                ..default()
            },
            trail,
            Transform::default(),
        ))
        .id();
    let other = world
        .spawn((
            Train {
                line: 1,
                distance: 20.,
                direction: 1,
                dwell: 0.,
            },
            RailLeg {
                from: stations[1],
                to: stations[3],
                path: TrackPath::between(Vec2::ZERO, Vec2::new(0., 160.)),
            },
            Transform::default(),
        ))
        .id();
    world.entity_mut(train).insert(PendingTransfer::Carriage {
        index: 1,
        target: Some(other),
    });
    let departed = world.spawn_empty().id();
    world.despawn(departed);
    let mut waiting = Passenger::new(Shape::Star);
    waiting.last_train = Some(departed);
    waiting.waiting = 13.75;
    waiting.transfers = 2;
    world
        .get_mut::<StationQueue>(stations[0])
        .unwrap()
        .passengers
        .push_back(waiting);
    let mut rider = Passenger::new(Shape::Square);
    rider.distance = 123.5;
    rider.last_train = Some(train);
    world
        .get_mut::<Onboard>(train)
        .unwrap()
        .passengers
        .push(rider);
    world.resource_mut::<PassengerStats>().generated = 3;
    world.resource_mut::<PassengerStats>().delivered = 1;
    world.resource_mut::<PassengerStats>().delivered_distance = 45.25;
    world.resource_mut::<GameClock>().elapsed = 37.5;
    world.resource_mut::<SessionStatus>().started = true;
    world.resource_mut::<Time<Virtual>>().set_relative_speed(2.);
    let trail_pose = world
        .get::<TrainTrail>(train)
        .unwrap()
        .pose(31., Vec2::ZERO, 0.);
    write(world, &path);

    let mut second = fixture();
    second.update();
    for _ in 0..32 {
        second.world_mut().spawn_empty();
    }
    file::load(&path)
        .unwrap()
        .unwrap()
        .restore(second.world_mut());
    let world = second.world_mut();
    assert_eq!(population(world), 2);
    assert_eq!(world.resource::<GameClock>().elapsed, 37.5);
    assert_eq!(world.resource::<Time<Virtual>>().relative_speed(), 2.);
    assert_eq!(world.resource::<PassengerStats>().delivered_distance, 45.25);
    let restored = world
        .query::<(Entity, &Train)>()
        .iter(world)
        .find(|(_, t)| t.line == 0)
        .unwrap()
        .0;
    let target = world
        .query::<(Entity, &Train)>()
        .iter(world)
        .find(|(_, t)| t.line == 1)
        .unwrap()
        .0;
    assert_ne!(restored, train);
    assert_eq!(world.get::<Train>(restored).unwrap().distance, 70.);
    assert_eq!(
        world.get::<RailLeg>(restored).unwrap().path.points,
        old_path.points
    );
    assert_eq!(
        world
            .get::<TrainTrail>(restored)
            .unwrap()
            .pose(31., Vec2::ZERO, 0.),
        trail_pose
    );
    assert_eq!(
        world.get::<Onboard>(restored).unwrap().passengers[0].last_train,
        Some(restored)
    );
    assert!(
        matches!(world.get::<PendingTransfer>(restored),Some(PendingTransfer::Carriage{index:1,target:Some(id)}) if *id==target)
    );
    let origin = world.resource::<Network>().lines[0].stops[0];
    assert!(world.get::<Interchange>(origin).is_some());
    assert_eq!(world.get::<Overcrowding>(origin).unwrap().seconds, 46.25);
    let waiting = world.get::<StationQueue>(origin).unwrap().passengers[0];
    assert_eq!((waiting.waiting, waiting.transfers), (13.75, 2));
    assert!(world.get_entity(waiting.last_train.unwrap()).is_err());
    for _ in 0..1000 {
        let new = world.spawn_empty().id();
        assert_ne!(Some(new), waiting.last_train);
    }
    action(&mut second, SessionAction::Resume);
    run(&mut second, 240);
    assert!(second.world().get::<PendingTransfer>(restored).is_none());
    assert_eq!(
        second
            .world()
            .get::<RollingStock>(restored)
            .unwrap()
            .carriages,
        0
    );
    assert_eq!(
        second
            .world()
            .get::<RollingStock>(target)
            .unwrap()
            .carriages,
        1
    );
    let world = second.world_mut();
    assert_eq!(
        population(world) as u64 + world.resource::<PassengerStats>().delivered,
        3
    );
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn weekly_choice_resumes_from_menu_without_granting_an_extra_locomotive() {
    let directory = directory("weekly");
    let path = directory.join("session.ron");
    let mut first = fixture();
    first.update();
    action(&mut first, SessionAction::NewGame);
    first.world_mut().resource_mut::<WeeklyProgress>().week = 2;
    first.world_mut().resource_mut::<WeeklyProgress>().offers =
        Some([Upgrade::Carriage, Upgrade::Tunnels]);
    first.world_mut().resource_mut::<Fleet>().locomotives = 4;
    first.world_mut().resource_mut::<GameClock>().elapsed = 84.;
    write(first.world_mut(), &path);
    let mut second = fixture();
    second.add_plugins(SessionPersistencePlugin::at(path));
    second.update();
    run(&mut second, 10);
    assert!(second.world().resource::<SessionStatus>().started);
    assert_eq!(
        *second.world().resource::<State<GameState>>().get(),
        GameState::Menu
    );
    assert_eq!(second.world().resource::<GameClock>().elapsed, 84.);
    action(&mut second, SessionAction::Resume);
    assert_eq!(
        *second.world().resource::<State<GameState>>().get(),
        GameState::Upgrade
    );
    action(&mut second, SessionAction::ChooseUpgrade(0));
    assert_eq!(
        *second.world().resource::<State<GameState>>().get(),
        GameState::Playing
    );
    assert_eq!(second.world().resource::<Fleet>().locomotives, 4);
    assert_eq!(second.world().resource::<Fleet>().carriages, 1);
    assert!(second.world().resource::<WeeklyProgress>().offers.is_none());
    second.world_mut().write_message(AppExit::Success);
    second.update();
    drop(second);
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn atomic_writes_reject_stale_jobs_and_invalid_snapshots_preserving_the_last_file() {
    let directory = directory("atomic");
    let path = directory.join("session.ron");
    let mut app = fixture();
    app.update();
    let snapshot = Snapshot::capture(app.world_mut());
    let gate = Arc::new(Mutex::new(0));
    assert!(file::write(&path, &snapshot, &gate, 0).unwrap());
    let before = std::fs::read(&path).unwrap();
    app.world_mut().resource_mut::<GameClock>().elapsed = f32::NAN;
    assert!(file::write(&path, &Snapshot::capture(app.world_mut()), &gate, 0).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), before);
    file::invalidate(&path, &gate).unwrap();
    assert!(!file::write(&path, &snapshot, &gate, 0).unwrap());
    assert!(!path.exists());
    assert!(file::write(&path, &snapshot, &gate, 1).unwrap());
    assert!(
        std::fs::read_dir(&directory)
            .unwrap()
            .all(|entry| entry.unwrap().path() == path)
    );
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn unknown_or_broken_files_never_partially_apply_or_get_overwritten() {
    for (name, text) in [
        ("future", "minimetro-session-v2\n()"),
        ("broken", "minimetro-session-v1\n(network:(unlocked:99))"),
    ] {
        let directory = directory(name);
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("session.ron");
        std::fs::write(&path, text).unwrap();
        let mut app = fixture();
        app.add_plugins(SessionPersistencePlugin::at(path.clone()));
        app.update();
        assert!(!app.world().resource::<SessionStatus>().started);
        assert_eq!(app.world().resource::<GameClock>().elapsed, 0.);
        assert_eq!(
            app.world_mut()
                .query::<&Station>()
                .iter(app.world())
                .count(),
            3
        );
        action(&mut app, SessionAction::NewGame);
        app.world_mut().write_message(AppExit::Success);
        app.update();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
        drop(app);
        std::fs::remove_dir_all(directory).unwrap();
    }
}

#[test]
fn exit_flushes_latest_state_defeat_clears_it_and_endless_can_be_saved_again() {
    let directory = directory("lifecycle");
    let path = directory.join("session.ron");
    let mut first = fixture();
    first.add_plugins(SessionPersistencePlugin::at(path.clone()));
    first.update();
    action(&mut first, SessionAction::NewGame);
    first.world_mut().resource_mut::<GameClock>().elapsed = 51.25;
    first.world_mut().write_message(AppExit::Success);
    first.update();
    let expected = first.world().resource::<GameClock>().elapsed;
    let mut probe = fixture();
    probe.update();
    file::load(&path)
        .unwrap()
        .unwrap()
        .restore(probe.world_mut());
    assert_eq!(probe.world().resource::<GameClock>().elapsed, expected);
    drop(probe);
    let station = first
        .world_mut()
        .query_filtered::<Entity, With<Station>>()
        .iter(first.world())
        .next()
        .unwrap();
    first.world_mut().resource_mut::<GameResult>().station = Some(station);
    first.update();
    assert!(!path.exists());
    first
        .world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::GameOver);
    first.update();
    action(&mut first, SessionAction::ContinueEndless);
    first.world_mut().write_message(AppExit::Success);
    first.update();
    assert!(file::load(&path).unwrap().is_some());
    drop(first);
    let mut second = fixture();
    second.add_plugins(SessionPersistencePlugin::at(path.clone()));
    second.update();
    assert!(second.world().resource::<SessionStatus>().started);
    assert_eq!(
        second
            .world()
            .resource::<crate::modes::ModeSelection>()
            .active,
        crate::modes::GameMode::Endless
    );
    drop(second);
    std::fs::remove_dir_all(directory).unwrap();
}

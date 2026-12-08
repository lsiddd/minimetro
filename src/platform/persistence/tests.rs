//! Save files cross real app/world boundaries; IDs and presentation cannot be reused.
use super::*;
use crate::game::{
    fleet::{Fleet, FleetPlugin, FleetUsage, RollingStock, TrainTrail},
    geometry::TrackPath,
    interchanges::{Interchange, InterchangeStock, InterchangeUsage},
    network::Network,
    passengers::{
        Onboard, Passenger, PassengerDemand, PassengerStats, PassengersPlugin, StationQueue,
    },
    progression::{Upgrade, WeeklyProgress},
    simulation::{RailLeg, SimulationPlugin, Train},
    state::{GameState, GameStatePlugin, Overcrowding},
    stations::{CityGenerator, Shape, Station, StationsPlugin},
    terrain::{River, Terrain, TerrainPlugin, TunnelUsage},
    transfers::{PendingTransfer, TransfersPlugin},
};
use bevy::{state::app::StatesPlugin, time::TimeUpdateStrategy};
use std::{path::Path, time::Duration};

fn fixture() -> App {
    let mut app = App::new();
    app.add_plugins((
        crate::test_support::minimal_plugins(),
        StatesPlugin,
        bevy::input::InputPlugin,
        GameStatePlugin,
        StationsPlugin,
        SimulationPlugin,
        PassengersPlugin,
        crate::application::session::SessionPlugin,
        FleetPlugin,
        crate::game::progression::ProgressionPlugin,
        crate::game::interchanges::InterchangesPlugin,
        TransfersPlugin,
        crate::game::statistics::StatisticsPlugin,
    ))
    .init_resource::<Network>()
    .add_plugins((
        crate::presentation::interaction::InteractionPlugin,
        crate::presentation::keyboard::KeyboardActionsPlugin,
    ))
    .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
        1. / 60.,
    )))
    .insert_resource(CityGenerator::seeded(42))
    .insert_resource(PassengerDemand::seeded(73))
    .insert_resource(WeeklyProgress::seeded(19));
    app
}
#[test]
fn long_train_and_backlog_efficiency_survive_save_and_restore() {
    use crate::game::modes::{Efficiency, GameMode, ModeSelection};
    let mut app = fixture();
    app.world_mut().resource_mut::<ModeSelection>().selected = GameMode::Endless;
    app.update();
    action(&mut app, SessionAction::NewGame);
    app.world_mut().resource_mut::<PassengerDemand>().enabled = false;
    let ids = app
        .world_mut()
        .query_filtered::<Entity, With<Station>>()
        .iter(app.world())
        .collect::<Vec<_>>();
    app.world_mut().resource_mut::<Network>().lines[0].stops = ids;
    app.world_mut().resource_mut::<Fleet>().carriages = 10;
    run(&mut app, 3);
    let train = app
        .world_mut()
        .query_filtered::<Entity, With<Train>>()
        .single(app.world())
        .unwrap();
    app.world_mut()
        .get_mut::<RollingStock>(train)
        .unwrap()
        .carriages = 10;
    app.world_mut().get_mut::<Onboard>(train).unwrap().capacity = 66;
    let station = app
        .world_mut()
        .query_filtered::<Entity, With<Station>>()
        .iter(app.world())
        .next()
        .unwrap();
    app.world_mut()
        .get_mut::<StationQueue>(station)
        .unwrap()
        .passengers
        .extend([Passenger::new(Shape::Star); 7]);
    app.world_mut().resource_mut::<PassengerStats>().delivered = 14;
    app.world_mut().resource_mut::<PassengerStats>().generated = 21;
    run(&mut app, 2);
    let before = app.world().resource::<Efficiency>().per_day();
    assert_eq!(before, 14.);
    let snapshot = Snapshot::capture(app.world_mut());
    let decoded: Snapshot = ron::from_str(&ron::to_string(&snapshot).unwrap()).unwrap();
    decoded.validate().unwrap();
    let mut restored = fixture();
    restored.update();
    decoded.restore(restored.world_mut());
    assert_eq!(
        restored
            .world_mut()
            .query::<&RollingStock>()
            .single(restored.world())
            .unwrap()
            .carriages,
        10
    );
    assert_eq!(
        restored
            .world_mut()
            .query::<&Onboard>()
            .single(restored.world())
            .unwrap()
            .capacity,
        66
    );
    assert_eq!(restored.world().resource::<Efficiency>().per_day(), before);
}

#[test]
fn all_city_profiles_and_osaka_spawn_limits_survive_a_snapshot_round_trip() {
    use crate::game::{
        maps::{CityMap, MapSelection},
        modes::{GameMode, ModeSelection},
    };
    for city in CityMap::ALL {
        let mut first = fixture();
        first.world_mut().resource_mut::<MapSelection>().selected = city;
        first.world_mut().resource_mut::<ModeSelection>().selected = GameMode::Endless;
        first.update();
        action(&mut first, SessionAction::NewGame);
        let snapshot = Snapshot::capture(first.world_mut());
        let decoded: Snapshot = ron::from_str(&ron::to_string(&snapshot).unwrap()).unwrap();
        decoded.validate().unwrap();
        let mut second = fixture();
        second.update();
        decoded.restore(second.world_mut());
        let world = second.world_mut();
        assert_eq!(world.resource::<MapSelection>().active, city);
        assert_eq!(
            world.resource::<Network>().unlocked,
            city.rules().initial_lines
        );
        assert_eq!(
            world.query::<&Station>().iter(world).count(),
            city.rules().initial_stations.len()
        );
        if city == CityMap::Osaka {
            let terrain = world.resource::<Terrain>().clone();
            assert!(
                world
                    .resource_mut::<CityGenerator>()
                    .next_station_for_city(
                        &[],
                        Shape::Square,
                        &terrain,
                        Vec2::new(800., 500.),
                        city
                    )
                    .is_none()
            );
        }
    }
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
            .resource::<crate::game::creative::CreativeEditor>()
            .displaced
            .len()
}

#[test]
fn unsupported_save_schema_is_rejected_and_preserved() {
    let directory = directory("unsupported-format");
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join("session.ron");
    let original = "unknown-session-format\n";
    std::fs::write(&path, original).unwrap();
    assert!(
        file::load(&path)
            .err()
            .unwrap()
            .contains("Formato de partida desconhecido")
    );
    let mut app = fixture();
    app.add_plugins(SessionPersistencePlugin::at(path.clone()));
    app.update();
    assert!(app.world().resource::<Store>().blocked);
    action(&mut app, SessionAction::NewGame);
    run(&mut app, 120);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), original);
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn invalid_velocity_cannot_replace_a_valid_save() {
    let directory = directory("invalid-velocity");
    let path = directory.join("session.ron");
    let mut app = fixture();
    app.update();
    action(&mut app, SessionAction::NewGame);
    let world = app.world_mut();
    let ids = world
        .query_filtered::<Entity, With<Station>>()
        .iter(world)
        .collect::<Vec<_>>();
    world.resource_mut::<Network>().lines[0].stops = ids[..2].to_vec();
    run(&mut app, 3);
    write(app.world_mut(), &path);
    let before = std::fs::read(&path).unwrap();
    let world = app.world_mut();
    let train = world
        .query_filtered::<Entity, With<Train>>()
        .single(world)
        .unwrap();
    for speed in [
        f32::NAN,
        f32::INFINITY,
        -1.,
        crate::game::motion::MAX_SPEED + 1.,
    ] {
        world
            .get_mut::<crate::game::simulation::TrainMotion>(train)
            .unwrap()
            .speed = speed;
        let snapshot = Snapshot::capture(world);
        assert!(file::write(&path, &snapshot, &Arc::default(), 0).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), before);
    }
    std::fs::remove_dir_all(directory).unwrap();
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
        crate::game::testing::corrupt_demand_phase(world, station, phase);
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
    // Only the occupied old rail dips across this river.
    world.resource_mut::<Terrain>().river = Some(River {
        centers: vec![Vec2::new(-400., -40.), Vec2::new(400., -40.)],
        half_width: 5.,
        ..default()
    });
    world.resource_mut::<InterchangeStock>().total = 3;
    world.resource_mut::<Fleet>().carriages = 3;
    world
        .resource_mut::<Fleet>()
        .serviced
        .extend([(0, 0), (1, 0)]);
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
                track_revision: 0,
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
                track_revision: 0,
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
    second.add_plugins(TerrainPlugin);
    second.update();
    for _ in 0..32 {
        second.world_mut().spawn_empty();
    }
    assert!(load_session(second.world_mut(), &path).unwrap());
    let world = second.world_mut();
    let fleet = world.resource::<FleetUsage>();
    assert_eq!((fleet.locomotives_free, fleet.carriages_free), (1, 2));
    assert_eq!(fleet.pending_transfers, 1);
    assert_eq!(&fleet.line_load.0[..2], &[1, 1]);
    assert_eq!(world.resource::<InterchangeUsage>().free, 2);
    let tunnels = world.resource::<TunnelUsage>();
    assert_eq!((tunnels.used, tunnels.available), (1, 2));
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
        world.get::<RailLeg>(restored).unwrap().path.points(),
        old_path.points()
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
    app.world_mut().resource_mut::<GameClock>().elapsed = f64::NAN;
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
        ("broken", "minimetro-session-v2\n(network:(unlocked:99))"),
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
            .resource::<crate::game::modes::ModeSelection>()
            .active,
        crate::game::modes::GameMode::Endless
    );
    drop(second);
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn an_invalid_new_session_keeps_the_last_published_save() {
    let directory = directory("failed-replacement");
    let path = directory.join("session.ron");
    let mut app = fixture();
    app.add_plugins(SessionPersistencePlugin::at(path.clone()));
    app.update();
    action(&mut app, SessionAction::NewGame);
    app.world_mut().write_message(AppExit::Success);
    app.update();
    let before = std::fs::read(&path).unwrap();

    let world = app.world_mut();
    world.trigger(SessionReset);
    world.resource_mut::<GameClock>().elapsed = f64::NAN;
    world.write_message(AppExit::Success);
    world.run_schedule(Last);
    assert_eq!(std::fs::read(&path).unwrap(), before);
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn a_restart_rejected_by_a_modal_never_invalidates_the_saved_session() {
    let directory = directory("rejected-restart");
    let path = directory.join("session.ron");
    let mut app = fixture();
    app.add_plugins(SessionPersistencePlugin::at(path.clone()));
    app.update();
    action(&mut app, SessionAction::NewGame);
    app.world_mut().write_message(AppExit::Success);
    app.update();
    action(&mut app, SessionAction::OpenGuide);
    let before = std::fs::read(&path).unwrap();
    let revision = *app.world().resource::<Store>().revision.lock().unwrap();
    action(&mut app, SessionAction::NewGame);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Guide
    );
    assert_eq!(
        *app.world().resource::<Store>().revision.lock().unwrap(),
        revision
    );
    assert_eq!(std::fs::read(&path).unwrap(), before);
    drop(app);
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn explicit_recovery_preserves_bad_save_and_allows_the_next_new_session_to_persist() {
    let directory =
        std::env::temp_dir().join(format!("minimetro-session-recovery-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join("session.ron");
    std::fs::write(&path, "incompatible save bytes").unwrap();
    let mut app = fixture();
    app.add_plugins(SessionPersistencePlugin::at(path.clone()));
    app.update();
    assert!(app.world().resource::<Store>().blocked);
    app.world_mut()
        .write_message(SessionAction::RecoverPersistence);
    app.update();
    assert!(!app.world().resource::<Store>().blocked);
    let archives = std::fs::read_dir(&directory)
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .collect::<Vec<_>>();
    assert_eq!(archives.len(), 1);
    assert_eq!(
        std::fs::read_to_string(&archives[0]).unwrap(),
        "incompatible save bytes"
    );
    action(&mut app, SessionAction::NewGame);
    app.world_mut().write_message(AppExit::Success);
    app.update();
    assert!(file::load(&path).unwrap().is_some());
    drop(app);
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn default_paths_follow_the_desktop_configuration_environment() {
    const EXPECTED: &str = "MINIMETRO_TEST_EXPECTED_DIRECTORY";
    if let Some(expected) = std::env::var_os(EXPECTED) {
        let directory = (!expected.is_empty()).then(|| PathBuf::from(expected));
        assert_eq!(
            crate::platform::preferences::config_path(),
            directory.as_ref().map(|p| p.join("preferences"))
        );
        assert_eq!(
            SessionPersistencePlugin::default().path,
            directory.map(|p| p.join("session.ron"))
        );
        return;
    }

    // Only the child reads the test environment. Other tests may resolve paths concurrently.
    let executable = std::env::current_exe().unwrap();
    let thread = std::thread::current();
    for (override_dir, xdg, home, expected) in [
        ("custom", "xdg", Some("home"), "custom"),
        ("", "xdg", Some("home"), "xdg/minimetro"),
        ("", "", Some("home"), "home/.config/minimetro"),
        ("", "", None, ""),
    ] {
        let mut child = std::process::Command::new(&executable);
        child
            .args(["--exact", thread.name().unwrap()])
            .current_dir(std::env::temp_dir())
            .env("MINIMETRO_CONFIG_DIR", override_dir)
            .env("XDG_CONFIG_HOME", xdg)
            .env_remove("HOME")
            .env(EXPECTED, expected);
        if let Some(home) = home {
            child.env("HOME", home);
        }
        let output = child.output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{stdout}"
        );
    }
}

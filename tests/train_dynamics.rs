//! Train service and kinematics through the actual fixed-step application.
use bevy::{prelude::*, time::TimeUpdateStrategy};
use mini_metro::{
    application::session::SessionAction,
    build_seeded_headless_app,
    game::{
        fleet::{Fleet, FleetCommand},
        modes::{GameMode, ModeSelection},
        motion::{ACCELERATION, DECELERATION, MAX_SPEED},
        network::Network,
        passengers::{Onboard, Passenger, PassengerDemand, PassengerStats, StationQueue},
        simulation::{RailLeg, Train, TrainMotion},
        state::GameState,
        stations::{Shape, Station},
        terrain::Terrain,
    },
    platform::persistence::{load_session, save_session},
};
use std::time::Duration;

fn fixture() -> (App, [Entity; 4]) {
    let mut app = build_seeded_headless_app(42);
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
        1. / 60.,
    )));
    app.update();
    app.world_mut().resource_mut::<ModeSelection>().selected = GameMode::Creative;
    app.world_mut().write_message(SessionAction::NewGame);
    app.update();
    app.update();
    let world = app.world_mut();
    let old = world
        .query_filtered::<Entity, With<Station>>()
        .iter(world)
        .collect::<Vec<_>>();
    for id in old {
        world.despawn(id);
    }
    world.resource_mut::<PassengerDemand>().enabled = false;
    world.resource_mut::<Terrain>().river = None;
    let ids = [
        (Shape::Circle, Vec2::ZERO),
        (Shape::Triangle, Vec2::new(130., 0.)),
        (Shape::Square, Vec2::new(260., 0.)),
        (Shape::Star, Vec2::new(130., 130.)),
    ]
    .map(|(shape, position)| world.spawn(Station { shape, position }).id());
    world.resource_mut::<Network>().lines[0].stops = ids[..3].to_vec();
    (app, ids)
}

fn train(app: &mut App) -> Entity {
    let world = app.world_mut();
    world
        .query::<(Entity, &Train)>()
        .iter(world)
        .find(|(_, t)| t.line == 0)
        .unwrap()
        .0
}

#[track_caller]
fn wait(app: &mut App, condition: impl Fn(&World) -> bool) {
    for _ in 0..900 {
        app.update();
        if condition(app.world()) {
            return;
        }
    }
    panic!("The train did not reach the expected state within fifteen simulated seconds");
}

fn queue(app: &mut App, station: Entity, shape: Shape, count: usize) {
    app.world_mut()
        .get_mut::<StationQueue>(station)
        .unwrap()
        .passengers
        .extend((0..count).map(|_| Passenger::new(shape)));
    app.world_mut().resource_mut::<PassengerStats>().generated += count as u64;
}

#[test]
fn an_empty_intermediate_station_is_passed_at_speed_but_the_terminal_requires_braking() {
    let (mut app, [_, middle, end, _]) = fixture();
    app.update();
    let id = train(&mut app);
    wait(&mut app, |w| w.get::<RailLeg>(id).unwrap().from == middle);
    let motion = app.world().get::<TrainMotion>(id).unwrap();
    assert!((motion.speed - MAX_SPEED).abs() < 0.001);
    assert_eq!(app.world().get::<Train>(id).unwrap().dwell, 0.);
    let mut previous = motion.speed;
    let mut braked = false;
    for _ in 0..300 {
        app.update();
        let t = app.world().get::<Train>(id).unwrap();
        let speed = app.world().get::<TrainMotion>(id).unwrap().speed;
        assert!((speed - previous) <= ACCELERATION / 60. + 0.002);
        assert!((previous - speed) <= DECELERATION / 60. + 0.002);
        braked |= speed < previous - 0.01;
        previous = speed;
        if app.world().get::<RailLeg>(id).unwrap().from == end {
            assert!(braked);
            assert_eq!(speed, 0.);
            assert!(t.dwell > 0.);
            assert_eq!(t.direction, -1);
            return;
        }
    }
    panic!("Terminal turnaround never occurred");
}

#[test]
fn a_waiting_passenger_is_picked_up_and_delivered_after_a_real_stop() {
    let (mut app, [_, middle, _, _]) = fixture();
    queue(&mut app, middle, Shape::Square, 1);
    app.update();
    let id = train(&mut app);
    wait(&mut app, |w| {
        !w.get::<Onboard>(id).unwrap().passengers.is_empty()
    });
    assert_eq!(app.world().get::<RailLeg>(id).unwrap().from, middle);
    assert_eq!(app.world().get::<TrainMotion>(id).unwrap().speed, 0.);
    assert!(app.world().get::<Train>(id).unwrap().dwell > 0.);
    wait(&mut app, |w| w.resource::<PassengerStats>().delivered == 1);
}

#[test]
fn waiting_passengers_without_a_route_still_require_a_stop() {
    let (mut app, [_, middle, _, _]) = fixture();
    queue(&mut app, middle, Shape::Star, 2);
    app.update();
    let id = train(&mut app);
    wait(&mut app, |w| w.get::<RailLeg>(id).unwrap().from == middle);
    assert_eq!(app.world().get::<TrainMotion>(id).unwrap().speed, 0.);
    assert_eq!(
        app.world()
            .get::<StationQueue>(middle)
            .unwrap()
            .passengers
            .len(),
        2
    );
}

#[test]
fn a_full_train_stops_at_occupied_stations_and_to_deliver() {
    let (mut app, [start, middle, _, _]) = fixture();
    queue(&mut app, start, Shape::Square, 6);
    queue(&mut app, middle, Shape::Square, 2);
    app.update();
    let id = train(&mut app);
    wait(&mut app, |w| w.get::<RailLeg>(id).unwrap().from == middle);
    assert_eq!(app.world().get::<Onboard>(id).unwrap().passengers.len(), 6);
    assert!(app.world().get::<Train>(id).unwrap().dwell > 0.);
    assert_eq!(app.world().get::<TrainMotion>(id).unwrap().speed, 0.);
    assert_eq!(
        app.world()
            .get::<StationQueue>(middle)
            .unwrap()
            .passengers
            .len(),
        2
    );
    wait(&mut app, |w| w.resource::<PassengerStats>().delivered == 6);
}

#[test]
fn an_interchange_still_stops_the_train_for_a_transfer_without_a_matching_destination() {
    let (mut app, [start, middle, _, star]) = fixture();
    app.world_mut().resource_mut::<Network>().lines[1].stops = vec![middle, star];
    queue(&mut app, start, Shape::Star, 3);
    app.update();
    let id = train(&mut app);
    wait(&mut app, |w| w.get::<RailLeg>(id).unwrap().from == middle);
    assert_eq!(app.world().get::<TrainMotion>(id).unwrap().speed, 0.);
    assert!(app.world().get::<Train>(id).unwrap().dwell > 0.);
    wait(&mut app, |w| w.resource::<PassengerStats>().delivered == 3);
}

#[test]
fn recall_stops_at_the_next_empty_station_and_preserves_the_riders() {
    let (mut app, [start, middle, _, _]) = fixture();
    queue(&mut app, start, Shape::Square, 2);
    app.update();
    let id = train(&mut app);
    wait(&mut app, |w| w.get::<Train>(id).unwrap().distance > 50.);
    let stock = app.world().resource::<Fleet>().locomotives;
    app.world_mut().write_message(FleetCommand::Recall(0));
    wait(&mut app, |w| w.get::<Train>(id).is_none());
    assert_eq!(
        app.world()
            .get::<StationQueue>(middle)
            .unwrap()
            .passengers
            .len(),
        2
    );
    assert_eq!(app.world().resource::<Fleet>().locomotives, stock);
}

#[test]
fn braking_for_traffic_remains_smooth_across_a_station_boundary() {
    let (mut app, [_, middle, end, _]) = fixture();
    app.update();
    let follower = train(&mut app);
    {
        let world = app.world_mut();
        // Leave the locomotive's full 65²/(2×55) braking distance before
        // the leader's clearance point, including the station boundary.
        world.get_mut::<Train>(follower).unwrap().distance = 90.;
        world.get_mut::<Train>(follower).unwrap().dwell = 0.;
        world.get_mut::<TrainMotion>(follower).unwrap().speed = MAX_SPEED;
        world.spawn((
            Train {
                track_revision: 0,
                line: 0,
                distance: 40.,
                direction: 1,
                dwell: 3.,
            },
            RailLeg {
                from: middle,
                to: end,
                path: mini_metro::game::geometry::TrackPath::between(
                    Vec2::new(130., 0.),
                    Vec2::new(260., 0.),
                ),
            },
            Transform::default(),
        ));
    }
    let mut previous = MAX_SPEED;
    let mut crossed = false;
    for _ in 0..100 {
        app.update();
        let world = app.world();
        let motion = world.get::<TrainMotion>(follower).unwrap();
        let leg = world.get::<RailLeg>(follower).unwrap();
        let t = world.get::<Train>(follower).unwrap();
        assert!(previous - motion.speed <= DECELERATION / 60. + 0.003);
        assert!(motion.speed - previous <= ACCELERATION / 60. + 0.003);
        previous = motion.speed;
        if leg.from == middle {
            crossed = true;
            assert!(
                t.distance <= 6.001,
                "The follower overlaps the stationary train"
            );
        }
    }
    assert!(crossed);
    assert!(previous < 0.01);
}

#[test]
fn save_resume_and_pause_preserve_velocity_and_a_committed_stop() {
    let (mut app, [start, _, _, _]) = fixture();
    queue(&mut app, start, Shape::Triangle, 1);
    app.update();
    let id = train(&mut app);
    wait(&mut app, |w| {
        let t = w.get::<Train>(id).unwrap();
        let m = w.get::<TrainMotion>(id).unwrap();
        t.distance > 115. && m.speed > 0. && m.speed < MAX_SPEED
    });
    let before = *app.world().get::<TrainMotion>(id).unwrap();
    let distance = app.world().get::<Train>(id).unwrap().distance;
    app.world_mut().write_message(SessionAction::Pause);
    app.update();
    // Actions are committed in Update, after this frame's fixed simulation.
    app.update();
    let paused = *app.world().get::<TrainMotion>(id).unwrap();
    for _ in 0..30 {
        app.update();
    }
    assert_eq!(
        app.world().get::<TrainMotion>(id).unwrap().speed,
        paused.speed
    );
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Paused
    );
    assert!(before.stop_at_next && distance > 115.);
    let path = std::env::temp_dir().join(format!("minimetro-motion-{}.ron", std::process::id()));
    save_session(app.world_mut(), &path).unwrap();
    let mut restored = build_seeded_headless_app(7);
    restored.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
        1. / 60.,
    )));
    restored.update();
    assert!(load_session(restored.world_mut(), &path).unwrap());
    let restored_id = train(&mut restored);
    let loaded = restored.world().get::<TrainMotion>(restored_id).unwrap();
    assert_eq!(loaded.speed, paused.speed);
    assert_eq!(loaded.stop_at_next, paused.stop_at_next);
    restored.world_mut().write_message(SessionAction::Resume);
    wait(&mut restored, |w| {
        w.resource::<PassengerStats>().delivered == 1
    });
    std::fs::remove_file(path).unwrap();
}

#[test]
fn shinkansen_reaches_double_speed_on_a_long_leg_and_survives_save_resume() {
    let (mut app, [start, _, end, _]) = fixture();
    app.world_mut().get_mut::<Station>(end).unwrap().position = Vec2::new(1800., 0.);
    app.world_mut().resource_mut::<Network>().lines[0].stops = vec![start, end];
    app.world_mut().resource_mut::<Fleet>().shinkansens = 1;
    app.update();
    let id = train(&mut app);
    wait(&mut app, |w| {
        w.get::<TrainMotion>(id).unwrap().speed > MAX_SPEED * 1.99
    });
    assert_eq!(
        app.world().get::<TrainMotion>(id).unwrap().shinkansen,
        Some(true)
    );
    let saved =
        std::env::temp_dir().join(format!("minimetro-shinkansen-{}.ron", std::process::id()));
    save_session(app.world_mut(), &saved).unwrap();
    assert!(load_session(app.world_mut(), &saved).unwrap());
    std::fs::remove_file(saved).unwrap();
    let id = train(&mut app);
    assert_eq!(
        app.world().get::<TrainMotion>(id).unwrap().shinkansen,
        Some(true)
    );
    assert!(app.world().get::<TrainMotion>(id).unwrap().speed > MAX_SPEED);
}

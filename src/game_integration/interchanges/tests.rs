use super::*;
use crate::{
    application::session::{SessionAction, SessionPlugin},
    game::{
        network::Network,
        passengers::{Passenger, PassengerDemand, PassengerStats, PassengersPlugin},
        pathfinding::Routing,
        simulation::{RailLeg, STATION_DWELL, SimulationPlugin, Train},
        state::{GameState, GameStatePlugin, Overcrowding},
        stations::{CityGenerator, Shape},
        terrain::Terrain,
    },
};

use bevy::{state::app::StatesPlugin, time::TimeUpdateStrategy};
use std::time::Duration;
fn fixture() -> (App, [Entity; 3]) {
    let mut app = App::new();
    app.add_plugins((
        crate::test_support::minimal_plugins(),
        StatesPlugin,
        bevy::input::InputPlugin,
        GameStatePlugin,
        SimulationPlugin,
        PassengersPlugin,
        SessionPlugin,
        InterchangesPlugin,
    ))
    .init_resource::<Network>()
    .add_plugins((
        crate::presentation::interaction::InteractionPlugin,
        crate::presentation::keyboard::KeyboardActionsPlugin,
    ))
    .init_resource::<CityGenerator>()
    .init_resource::<Terrain>()
    .insert_state(GameState::Playing)
    .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
        1.0 / 60.0,
    )));
    app.world_mut().resource_mut::<PassengerDemand>().enabled = false;
    let ids = [Shape::Circle, Shape::Triangle, Shape::Star]
        .into_iter()
        .enumerate()
        .map(|(i, shape)| {
            app.world_mut()
                .spawn(Station {
                    shape,
                    position: Vec2::new(i as f32 * 130.0, 0.0),
                })
                .id()
        })
        .collect::<Vec<_>>();
    (app, ids.try_into().unwrap())
}
fn run(app: &mut App, n: usize) {
    for _ in 0..n {
        app.update();
    }
}

#[test]
fn a_pending_defeat_blocks_interchange_installation_before_the_state_transition() {
    let (mut app, ids) = fixture();
    run(&mut app, 2);
    app.world_mut().resource_mut::<InterchangeStock>().total = 1;
    app.world_mut()
        .get_mut::<StationQueue>(ids[0])
        .unwrap()
        .passengers
        .extend([Passenger::new(Shape::Star); 7]);
    app.world_mut().resource_mut::<PassengerStats>().generated = 7;
    app.world_mut()
        .get_mut::<Overcrowding>(ids[0])
        .unwrap()
        .seconds = crate::game::state::OVERCROWDING_DEFEAT_SECONDS;
    app.world_mut().write_message(InstallInterchange(ids[0]));
    app.update();
    assert_eq!(
        app.world()
            .resource::<crate::game::state::GameResult>()
            .station,
        Some(ids[0])
    );
    assert!(app.world().get::<Interchange>(ids[0]).is_none());
    assert_eq!(
        app.world().get::<StationQueue>(ids[0]).unwrap().capacity,
        crate::game::passengers::STATION_CAPACITY
    );
    assert_eq!(app.world().resource::<InterchangeUsage>().free, 1);
}
#[test]
fn integration_is_permanent_uses_one_upgrade_and_preserves_waiting_passengers() {
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<InterchangeStock>().total = 1;
    app.world_mut()
        .get_mut::<StationQueue>(ids[0])
        .unwrap()
        .passengers
        .extend([Passenger::new(Shape::Star); 12]);
    app.world_mut().resource_mut::<PassengerStats>().generated = 12;
    app.world_mut()
        .get_mut::<Overcrowding>(ids[0])
        .unwrap()
        .seconds = 8.0;
    for station in [ids[0], ids[0], ids[1]] {
        app.world_mut().write_message(InstallInterchange(station));
    }
    run(&mut app, 3);
    assert_eq!(
        app.world().get::<StationQueue>(ids[0]).unwrap().capacity,
        18
    );
    assert_eq!(
        app.world()
            .get::<StationQueue>(ids[0])
            .unwrap()
            .passengers
            .len(),
        12
    );
    assert_eq!(app.world().get::<StationQueue>(ids[1]).unwrap().capacity, 6);
    assert!(app.world().get::<Interchange>(ids[0]).is_some());
    assert!(app.world().get::<Interchange>(ids[1]).is_none());
    assert_eq!(app.world().resource::<InterchangeUsage>().free, 0);
    run(&mut app, 600);
    assert_eq!(
        app.world().get::<Overcrowding>(ids[0]).unwrap().seconds,
        0.0
    );
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Playing
    );
    assert_eq!(
        app.world()
            .get::<StationQueue>(ids[0])
            .unwrap()
            .passengers
            .len(),
        12
    );
}
#[test]
fn upgraded_stations_have_faster_initial_service_and_refresh_route_costs() {
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<Network>().lines[0].stops = ids.to_vec();
    app.world_mut()
        .get_mut::<StationQueue>(ids[0])
        .unwrap()
        .passengers
        .push_back(Passenger::new(Shape::Triangle));
    app.world_mut().resource_mut::<PassengerStats>().generated = 1;
    run(&mut app, 2);
    let before = app.world().resource::<Routing>().cost(ids[0], Shape::Star);
    app.world_mut().resource_mut::<InterchangeStock>().total = 2;
    app.world_mut().write_message(InstallInterchange(ids[0]));
    app.world_mut().write_message(InstallInterchange(ids[1]));
    run(&mut app, 3);
    let after = app.world().resource::<Routing>().cost(ids[0], Shape::Star);
    assert!((before - after - 2.0 * (STATION_DWELL - INTERCHANGE_DWELL)).abs() < 0.001);
    // Inspect service at the next integrated station using the actual movement system.
    for _ in 0..300 {
        app.update();
        let world = app.world_mut();
        let mut trains = world.query::<(&Train, &RailLeg)>();
        let (train, leg) = trains.single(world).unwrap();
        if leg.from == ids[1] {
            // Loading a rider adds its temporal operation before release; the
            // interchange halves loading cadence, not every entire stop.
            assert!(train.dwell > 0.0);
            assert!(
                train.dwell
                    <= crate::game::passengers::DEPARTURE_DELAY_SECONDS
                        + crate::game::passengers::PASSENGER_SERVICE_SECONDS * 0.5
                        + 0.001
            );
            return;
        }
    }
    panic!("Train did not arrive at the integrated station");
}
#[test]
fn upgrade_works_while_paused_but_is_blocked_in_a_weekly_modal() {
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<InterchangeStock>().total = 2;
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Paused);
    run(&mut app, 2);
    app.world_mut().write_message(InstallInterchange(ids[0]));
    run(&mut app, 2);
    assert!(app.world().get::<Interchange>(ids[0]).is_some());
    app.world_mut().resource_mut::<WeeklyProgress>().offers = Some([
        crate::game::progression::Upgrade::Interchange,
        crate::game::progression::Upgrade::Tunnels,
    ]);
    app.world_mut().write_message(InstallInterchange(ids[1]));
    run(&mut app, 2);
    assert!(app.world().get::<Interchange>(ids[1]).is_none());
}
#[test]
fn restart_removes_integrations_and_their_stock() {
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<InterchangeStock>().total = 1;
    app.world_mut().write_message(InstallInterchange(ids[0]));
    run(&mut app, 3);
    app.world_mut().write_message(SessionAction::NewGame);
    run(&mut app, 3);
    let world = app.world_mut();
    assert_eq!(
        world
            .query_filtered::<Entity, With<Interchange>>()
            .iter(world)
            .count(),
        0
    );
    assert_eq!(world.resource::<InterchangeStock>().total, 0);
    assert_eq!(world.resource::<InterchangeUsage>().free, 0);
    assert!(
        world
            .query::<&StationQueue>()
            .iter(world)
            .all(|q| q.capacity == 6)
    );
}

use crate::game::testing::delete_station;
// Editor tests use the production session and passenger schedules.
use super::*;
use crate::{
    application::session::{SessionAction, SessionPlugin},
    game::{
        fleet::FleetPlugin,
        passengers::{PassengerDemand, PassengerStats, PassengersPlugin},
        progression::ProgressionPlugin,
        simulation::SimulationPlugin,
        state::{GameClock, GameStatePlugin},
        stations::{CityGenerator, StationsPlugin},
    },
};

use bevy::{state::app::StatesPlugin, time::TimeUpdateStrategy};
use std::time::Duration;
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
        SessionPlugin,
        FleetPlugin,
        ProgressionPlugin,
        CreativePlugin,
        crate::game::interchanges::InterchangesPlugin,
    ))
    .init_resource::<Network>()
    .add_plugins((
        crate::presentation::interaction::InteractionPlugin,
        crate::presentation::keyboard::KeyboardActionsPlugin,
    ))
    .insert_resource(CityGenerator::seeded(9))
    .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
        1. / 60.,
    )));
    run(&mut app, 2);
    app.world_mut().resource_mut::<ModeSelection>().selected = GameMode::Creative;
    app.world_mut().write_message(SessionAction::NewGame);
    run(&mut app, 3);
    app.world_mut().resource_mut::<PassengerDemand>().enabled = false;
    *app.world_mut().resource_mut::<Terrain>() = default();
    app
}
fn run(app: &mut App, frames: usize) {
    for _ in 0..frames {
        app.update();
    }
}
fn command(app: &mut App, command: CreativeCommand) {
    app.world_mut().write_message(command);
    run(app, 2);
}
fn conserved(app: &mut App) {
    let world = app.world_mut();
    let queued: usize = world
        .query::<&StationQueue>()
        .iter(world)
        .map(|queue| queue.passengers.len())
        .sum();
    let aboard: usize = world
        .query::<&Onboard>()
        .iter(world)
        .map(|onboard| onboard.passengers.len())
        .sum();
    let stats = world.resource::<PassengerStats>();
    assert_eq!(
        stats.generated,
        stats.delivered
            + (queued + aboard + world.resource::<CreativeEditor>().displaced.len()) as u64
    );
}
#[test]
fn creative_session_has_unlimited_resources_and_no_growth_or_weekly_modal() {
    let mut app = fixture();
    assert_eq!(app.world().resource::<Network>().unlocked, 7);
    assert_eq!(
        app.world()
            .resource::<crate::game::fleet::Fleet>()
            .carriages,
        UNLIMITED
    );
    assert_eq!(
        app.world()
            .resource::<crate::game::interchanges::InterchangeStock>()
            .total,
        UNLIMITED
    );
    app.world_mut().resource_mut::<GameClock>().elapsed = 200.;
    run(&mut app, 1100);
    let world = app.world_mut();
    assert_eq!(world.query::<&Station>().iter(world).count(), 3);
    assert_eq!(
        *world.resource::<State<GameState>>().get(),
        GameState::Playing
    );
    assert!(
        world
            .resource::<crate::game::progression::WeeklyProgress>()
            .offers
            .is_none()
    );
}
#[test]
fn deleting_an_occupied_endpoint_preserves_every_rider_and_can_empty_and_rebuild_the_city() {
    let mut app = fixture();
    let world = app.world_mut();
    let ids = world
        .query_filtered::<Entity, With<Station>>()
        .iter(world)
        .collect::<Vec<_>>();
    world.resource_mut::<Network>().lines[0].stops = ids[..2].to_vec();
    world.get_mut::<Station>(ids[0]).unwrap().shape = Shape::Circle;
    world.get_mut::<Station>(ids[1]).unwrap().shape = Shape::Square;
    world
        .get_mut::<StationQueue>(ids[0])
        .unwrap()
        .passengers
        .extend([Passenger::new(Shape::Square); 12]);
    world.resource_mut::<PassengerStats>().generated = 12;
    run(&mut app, 50);
    let world = app.world_mut();
    assert!(
        world
            .query::<&Onboard>()
            .iter(world)
            .any(|onboard| !onboard.passengers.is_empty())
    );
    conserved(&mut app);
    for station in ids {
        command(&mut app, CreativeCommand::Delete(station));
        conserved(&mut app);
    }
    let world = app.world_mut();
    assert_eq!(world.query::<&Station>().iter(world).count(), 0);
    assert_eq!(world.query::<&Train>().iter(world).count(), 0);
    assert_eq!(
        world.resource::<CreativeEditor>().displaced.len() as u64
            + world.resource::<PassengerStats>().delivered,
        12
    );
    command(
        &mut app,
        CreativeCommand::Add {
            position: Vec2::ZERO,
            shape: Shape::Circle,
        },
    );
    assert!(
        app.world()
            .resource::<CreativeEditor>()
            .displaced
            .is_empty()
    );
    conserved(&mut app);
}
#[test]
fn placement_rejects_water_overlap_and_nonfinite_coordinates_and_editor_is_mode_guarded() {
    let mut app = fixture();
    *app.world_mut().resource_mut::<Terrain>() = Terrain::river_map();
    let world = app.world_mut();
    let occupied = world
        .query::<&Station>()
        .iter(world)
        .next()
        .unwrap()
        .position;
    for position in [
        occupied,
        Vec2::new(f32::NAN, 0.),
        Vec2::new(0., -30.),
        Vec2::new(1000., 0.),
    ] {
        command(
            &mut app,
            CreativeCommand::Add {
                position,
                shape: Shape::Star,
            },
        );
    }
    let world = app.world_mut();
    assert_eq!(world.query::<&Station>().iter(world).count(), 3);
    let station = world
        .query_filtered::<Entity, With<Station>>()
        .iter(world)
        .next()
        .unwrap();
    world.resource_mut::<ModeSelection>().active = GameMode::Normal;
    command(&mut app, CreativeCommand::Delete(station));
    assert!(app.world().get::<Station>(station).is_some());
}

#[test]
fn station_shape_and_flow_edits_preserve_identity_and_weight_passenger_origins() {
    let mut app = fixture();
    let world = app.world_mut();
    let ids = world
        .query_filtered::<Entity, With<Station>>()
        .iter(world)
        .collect::<Vec<_>>();
    for entity in &ids {
        world.entity_mut(*entity).insert(StationDemand::Quiet);
    }
    world.entity_mut(ids[0]).insert(StationDemand::Busy);
    *world.resource_mut::<PassengerDemand>() = PassengerDemand::seeded(42);
    run(&mut app, 500);
    assert!(
        !app.world()
            .get::<StationQueue>(ids[0])
            .unwrap()
            .passengers
            .is_empty()
    );
    for entity in &ids[1..] {
        assert!(
            app.world()
                .get::<StationQueue>(*entity)
                .unwrap()
                .passengers
                .is_empty()
        );
    }
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Paused);
    run(&mut app, 2);
    let queue = app.world().get::<StationQueue>(ids[0]).unwrap().clone();
    command(
        &mut app,
        CreativeCommand::Reshape {
            station: ids[0],
            shape: Shape::Star,
        },
    );
    assert_eq!(
        app.world().get::<Station>(ids[0]).unwrap().shape,
        Shape::Star
    );
    assert_eq!(*app.world().get::<StationQueue>(ids[0]).unwrap(), queue);
    command(&mut app, CreativeCommand::CycleDemand(ids[0]));
    assert_eq!(
        *app.world().get::<StationDemand>(ids[0]).unwrap(),
        StationDemand::Quiet
    );
    conserved(&mut app);
}

#[test]
fn unlimited_stock_can_be_allocated_repeatedly_and_normal_restart_restores_limits() {
    use crate::game::fleet::Fleet;
    use crate::game::fleet::FleetCommand;
    use crate::game::interchanges::InstallInterchange;
    use crate::game::interchanges::Interchange;
    let mut app = fixture();
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Paused);
    run(&mut app, 2);
    let world = app.world_mut();
    let ids = world
        .query_filtered::<Entity, With<Station>>()
        .iter(world)
        .collect::<Vec<_>>();
    world.resource_mut::<Network>().lines[0].stops = ids[..2].to_vec();
    for _ in 0..12 {
        world.write_message(FleetCommand::Deploy(0));
    }
    for entity in &ids {
        world.write_message(InstallInterchange(*entity));
    }
    run(&mut app, 3);
    let world = app.world_mut();
    assert_eq!(world.query::<&Train>().iter(world).count(), 12);
    assert_eq!(world.query::<&Interchange>().iter(world).count(), 3);
    world.resource_mut::<ModeSelection>().selected = GameMode::Normal;
    world.write_message(SessionAction::NewGame);
    run(&mut app, 3);
    assert_eq!(app.world().resource::<Network>().unlocked, 3);
    assert_eq!(app.world().resource::<Fleet>().locomotives, 3);
    assert_eq!(app.world().resource::<Fleet>().carriages, 0);
    assert_eq!(
        app.world()
            .resource::<crate::game::terrain::TunnelBudget>()
            .total,
        3
    );
    assert!(
        app.world()
            .resource::<CreativeEditor>()
            .displaced
            .is_empty()
    );
}

#[test]
fn removing_a_platform_preserves_accrued_waiting_on_a_different_clock() {
    let mut app = fixture();
    let world = app.world_mut();
    let stations = world
        .query_filtered::<Entity, With<Station>>()
        .iter(world)
        .collect::<Vec<_>>();
    let source = stations[0];
    world
        .get_mut::<StationQueue>(source)
        .unwrap()
        .passengers
        .push_back(Passenger::new(crate::game::stations::Shape::Circle));
    run(&mut app, 90);
    let queue = app.world().get::<StationQueue>(source).unwrap();
    let before = queue.waiting_time(queue.passengers.front().unwrap());
    assert!(before > 1.);
    // Newly created platforms can have a much younger local waiting clock.
    for &station in &stations[1..] {
        app.world_mut()
            .entity_mut(station)
            .insert(StationQueue::default());
    }
    delete_station(app.world_mut(), source);
    run(&mut app, 2);
    let world = app.world_mut();
    let waiting = world
        .query::<&StationQueue>()
        .iter(world)
        .flat_map(|q| q.settled_passengers())
        .collect::<Vec<_>>();
    assert_eq!(waiting.len(), 1);
    assert!(waiting[0].waiting >= before && waiting[0].waiting < before + 0.1);
}

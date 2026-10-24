//! City rules verified through the production session, generation and pressure schedules.
use super::*;
use crate::{
    application::session::{SessionAction, SessionPlugin},
    game::{
        creative::{CreativeCommand, CreativePlugin},
        interchanges::{InstallInterchange, InterchangeStock, InterchangesPlugin},
        modes::{GameMode, ModeSelection},
        network::Network,
        passengers::{Passenger, PassengerDemand, PassengersPlugin, StationQueue},
        simulation::SimulationPlugin,
        state::{GameState, GameStatePlugin, Overcrowding},
        stations::{Shape, Station, StationsPlugin},
        terrain::TunnelBudget,
    },
};

use bevy::{state::app::StatesPlugin, time::TimeUpdateStrategy};
fn fixture(map: CityMap, mode: GameMode) -> App {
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
        InterchangesPlugin,
        CreativePlugin,
    ))
    .init_resource::<Network>()
    .add_plugins((
        crate::presentation::interaction::InteractionPlugin,
        crate::presentation::keyboard::KeyboardActionsPlugin,
    ))
    .insert_resource(TimeUpdateStrategy::ManualDuration(
        std::time::Duration::from_millis(50),
    ))
    .insert_resource(crate::game::random::SessionSeed(Some(42)));
    app.world_mut().resource_mut::<MapSelection>().selected = map;
    app.world_mut().resource_mut::<ModeSelection>().selected = mode;
    app.update();
    action(&mut app, SessionAction::NewGame);
    app.world_mut().resource_mut::<PassengerDemand>().enabled = false;
    app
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
#[test]
fn every_city_initializes_its_queues_and_crossing_budget_in_all_scored_modes() {
    for map in CityMap::ALL {
        for mode in [GameMode::Normal, GameMode::Endless, GameMode::Extreme] {
            let mut app = fixture(map, mode);
            let expected = map.rules();
            assert_eq!(
                app.world().resource::<TunnelBudget>().total,
                expected.initial_tunnels
            );
            let world = app.world_mut();
            let mut queues = world.query::<&StationQueue>();
            assert_eq!(queues.iter(world).count(), 3);
            assert!(
                queues
                    .iter(world)
                    .all(|queue| queue.capacity == expected.station_capacity)
            );
        }
    }
}
#[test]
fn paris_can_use_dense_pockets_that_london_cannot_and_keeps_its_active_demand() {
    use crate::game::stations::CityGenerator;
    let occupied = [Vec2::ZERO];
    for (city, can_fit) in [(CityMap::London, false), (CityMap::Paris, true)] {
        let station = CityGenerator::seeded(42).next_station_for_city(
            &occupied,
            Shape::Circle,
            &Terrain::default(),
            Vec2::new(85., 1.),
            city,
        );
        assert_eq!(station.is_some(), can_fit);
        if let Some(station) = station {
            assert!(station.position.length() >= city.rules().station_spacing);
        }
    }
    fn generated(city: CityMap, selected: CityMap) -> u64 {
        let mut app = fixture(city, GameMode::Endless);
        app.insert_resource(PassengerDemand::seeded(42));
        app.world_mut().resource_mut::<MapSelection>().selected = selected;
        run(&mut app, 1000);
        app.world()
            .resource::<crate::game::passengers::PassengerStats>()
            .generated
    }
    let paris = generated(CityMap::Paris, CityMap::Paris);
    assert_eq!(paris, generated(CityMap::Paris, CityMap::London));
    assert!(paris > generated(CityMap::London, CityMap::London));
}
#[test]
fn paris_growth_preserves_small_platforms_and_five_waiters_start_the_real_countdown() {
    let mut app = fixture(CityMap::Paris, GameMode::Normal);
    // The default calendar uses a time-based seed; keep this timing assertion reproducible.
    app.insert_resource(crate::game::stations::CityGenerator::seeded(42));
    let world = app.world_mut();
    let station = world
        .query_filtered::<Entity, With<Station>>()
        .iter(world)
        .next()
        .unwrap();
    world
        .get_mut::<StationQueue>(station)
        .unwrap()
        .passengers
        .extend([Passenger::new(Shape::Circle); 4]);
    run(&mut app, 20);
    assert_eq!(
        app.world().get::<Overcrowding>(station).unwrap().seconds,
        0.
    );
    app.world_mut()
        .get_mut::<StationQueue>(station)
        .unwrap()
        .passengers
        .push_back(Passenger::new(Shape::Triangle));
    run(&mut app, 20);
    assert!(app.world().get::<Overcrowding>(station).unwrap().seconds > 0.9);
    action(&mut app, SessionAction::Pause);
    let pressure = app.world().get::<Overcrowding>(station).unwrap().seconds;
    run(&mut app, 20);
    assert_eq!(
        app.world().get::<Overcrowding>(station).unwrap().seconds,
        pressure
    );
    app.world_mut().resource_mut::<InterchangeStock>().total = 1;
    app.world_mut().write_message(InstallInterchange(station));
    run(&mut app, 2);
    assert_eq!(
        app.world().get::<StationQueue>(station).unwrap().capacity,
        18
    );
    assert_eq!(
        app.world()
            .get::<StationQueue>(station)
            .unwrap()
            .passengers
            .len(),
        5
    );
    action(&mut app, SessionAction::Resume);
    run(&mut app, 340);
    let world = app.world_mut();
    let mut queues = world.query::<(Entity, &StationQueue)>();
    assert!(queues.iter(world).count() > 3);
    assert!(
        queues
            .iter(world)
            .all(|(entity, queue)| queue.capacity == if entity == station { 18 } else { 4 })
    );
    assert_eq!(world.get::<Overcrowding>(station).unwrap().seconds, 0.);
}
#[test]
fn menu_selection_resume_and_restart_do_not_mix_city_rules() {
    let mut app = fixture(CityMap::Paris, GameMode::Endless);
    action(&mut app, SessionAction::Menu);
    app.world_mut().resource_mut::<MapSelection>().selected = CityMap::London;
    action(&mut app, SessionAction::Resume);
    assert_eq!(
        app.world().resource::<MapSelection>().active,
        CityMap::Paris
    );
    assert_eq!(app.world().resource::<TunnelBudget>().total, 4);
    let world = app.world_mut();
    assert!(
        world
            .query::<&StationQueue>()
            .iter(world)
            .all(|queue| queue.capacity == 4)
    );
    action(&mut app, SessionAction::NewGame);
    assert_eq!(
        app.world().resource::<MapSelection>().active,
        CityMap::London
    );
    assert_eq!(app.world().resource::<TunnelBudget>().total, 3);
    let world = app.world_mut();
    let mut queues = world.query::<&StationQueue>();
    assert_eq!(queues.iter(world).count(), 3);
    assert!(queues.iter(world).all(|queue| queue.capacity == 6));
}
#[test]
fn creative_paris_keeps_city_platforms_with_unlimited_resources_and_no_defeat() {
    let mut app = fixture(CityMap::Paris, GameMode::Creative);
    assert_eq!(
        app.world().resource::<TunnelBudget>().total,
        crate::game::creative::UNLIMITED
    );
    let world = app.world_mut();
    let occupied = world
        .query::<&Station>()
        .iter(world)
        .map(|station| station.position)
        .collect::<Vec<_>>();
    let position = (-4..=4)
        .flat_map(|x| (-2..=2).map(move |y| Vec2::new(x as f32 * 100., y as f32 * 100.)))
        .find(|point| {
            world.resource::<Terrain>().is_land(*point, 22.)
                && occupied.iter().all(|other| other.distance(*point) >= 55.)
        })
        .unwrap();
    world.write_message(CreativeCommand::Add {
        position,
        shape: Shape::Diamond,
    });
    run(&mut app, 2);
    let world = app.world_mut();
    let station = world
        .query::<(Entity, &Station)>()
        .iter(world)
        .find(|(_, station)| station.position == position)
        .unwrap()
        .0;
    world
        .get_mut::<StationQueue>(station)
        .unwrap()
        .passengers
        .extend([Passenger::new(Shape::Triangle); 5]);
    run(&mut app, 750);
    assert_eq!(
        app.world().get::<StationQueue>(station).unwrap().capacity,
        4
    );
    assert_eq!(
        app.world().get::<Overcrowding>(station).unwrap().seconds,
        0.
    );
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Playing
    );
}

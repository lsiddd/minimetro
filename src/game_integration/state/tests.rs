//! Tests the complete lifecycle using the production fixed-step schedules.
use super::*;
use crate::{
    application::session::{SessionAction, SessionPlugin},
    game::{
        network::Network,
        passengers::{Onboard, Passenger, PassengerDemand, PassengerStats, PassengersPlugin},
        simulation::{RailLeg, SimulationPlugin},
        stations::{Shape, StationsPlugin},
    },
};

use bevy::{state::app::StatesPlugin, time::TimeUpdateStrategy};
use std::time::Duration;

#[test]
fn an_hour_of_fixed_ticks_preserves_clock_precision_and_day_boundaries() {
    let mut world = World::new();
    let delta = Duration::from_nanos(16_666_667);
    let mut time = Time::<Fixed>::default();
    time.advance_by(delta);
    world.insert_resource(time);
    world.insert_resource(GameClock::default());
    let mut schedule = crate::game::testing::clock_schedule();
    schedule.set_executor(bevy::ecs::schedule::SingleThreadedExecutor::default());
    for _ in 0..216_000 {
        schedule.run(&mut world);
    }
    let expected = 216_000. * delta.as_secs_f64();
    let clock = world.resource::<GameClock>();
    assert!(
        (clock.elapsed - expected).abs() < 1e-7,
        "{} vs {expected}",
        clock.elapsed
    );
    assert_eq!(clock.day(), 181);
}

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
    ))
    .init_resource::<Network>()
    .add_plugins((
        crate::presentation::interaction::InteractionPlugin,
        crate::presentation::keyboard::KeyboardActionsPlugin,
    ))
    .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
        1.0 / 60.0,
    )));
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
fn duplicate_new_game_requests_create_only_one_initial_city() {
    let mut app = fixture();
    app.update();
    app.world_mut().write_message(SessionAction::NewGame);
    app.world_mut().write_message(SessionAction::NewGame);
    run(&mut app, 2);
    let world = app.world_mut();
    assert_eq!(world.query::<&Station>().iter(world).count(), 3);
    for shape in Shape::BASIC {
        assert_eq!(
            world
                .query::<&Station>()
                .iter(world)
                .filter(|station| station.shape == shape)
                .count(),
            1
        );
    }
    action(&mut app, SessionAction::NewGame);
    let world = app.world_mut();
    assert_eq!(world.query::<&Station>().iter(world).count(), 3);
}
fn overcrowd(app: &mut App) -> Entity {
    app.world_mut().resource_mut::<PassengerDemand>().enabled = false;
    let world = app.world_mut();
    let mut stations = world.query::<(Entity, &Station)>();
    let (entity, station) = stations.iter(world).next().unwrap();
    let destination = if station.shape == Shape::Circle {
        Shape::Square
    } else {
        Shape::Circle
    };
    world
        .get_mut::<StationQueue>(entity)
        .unwrap()
        .passengers
        .extend([Passenger::new(destination); 7]);
    world.resource_mut::<PassengerStats>().generated += 7;
    entity
}
#[test]
fn menu_freezes_simulation_and_new_game_initializes_clean_session() {
    let mut app = fixture();
    run(&mut app, 300);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Menu
    );
    assert_eq!(app.world().resource::<GameClock>().elapsed, 0.0);
    assert_eq!(app.world().resource::<PassengerStats>().generated, 0);
    action(&mut app, SessionAction::NewGame);
    run(&mut app, 100);
    assert!(app.world().resource::<GameClock>().elapsed > 1.0);
    let world = app.world_mut();
    assert_eq!(world.query::<&Station>().iter(world).count(), 3);
}
#[test]
fn sustained_overcrowding_causes_game_over_and_freezes_the_session() {
    let mut app = fixture();
    action(&mut app, SessionAction::NewGame);
    let station = overcrowd(&mut app);
    run(&mut app, 600);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Playing
    );
    assert!((app.world().get::<Overcrowding>(station).unwrap().seconds - 10.0).abs() < 0.01);
    run(&mut app, 2300);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::GameOver
    );
    assert_eq!(app.world().resource::<GameResult>().station, Some(station));
    let clock = app.world().resource::<GameClock>().elapsed;
    let generated = app.world().resource::<PassengerStats>().generated;
    let world = app.world_mut();
    let count = world.query::<&Station>().iter(world).count();
    run(&mut app, 600);
    assert_eq!(app.world().resource::<GameClock>().elapsed, clock);
    assert_eq!(
        app.world().resource::<PassengerStats>().generated,
        generated
    );
    let world = app.world_mut();
    assert_eq!(world.query::<&Station>().iter(world).count(), count);
}

#[test]
fn the_defeat_tick_updates_every_station_independently_of_entity_order() {
    fn pressure_after_defeat(reverse: bool, simultaneous: bool) -> (Vec<f32>, Vec2) {
        let mut app = fixture();
        action(&mut app, SessionAction::NewGame);
        let world = app.world_mut();
        world.resource_mut::<PassengerDemand>().enabled = false;
        let old = world
            .query_filtered::<Entity, With<Station>>()
            .iter(world)
            .collect::<Vec<_>>();
        for entity in old {
            world.despawn(entity);
        }
        let mut stations = vec![
            (-200.0, OVERCROWDING_DEFEAT_SECONDS - 0.001),
            (0.0, 10.0),
            (200.0, 20.0),
        ];
        if simultaneous {
            stations[2].1 = OVERCROWDING_DEFEAT_SECONDS - 0.001;
        }
        if reverse {
            stations.reverse();
        }
        for (x, seconds) in stations {
            world.spawn((
                Station {
                    shape: Shape::Circle,
                    position: Vec2::new(x, 0.0),
                },
                {
                    let mut value = StationQueue::default();
                    value.passengers = [Passenger::new(Shape::Square); 7].into();
                    value
                },
                Overcrowding { seconds },
            ));
        }
        app.update();
        let world = app.world_mut();
        let defeated = world
            .resource::<GameResult>()
            .station
            .expect("Defeat on the first tick");
        let position = world.get::<Station>(defeated).unwrap().position;
        let mut pressures = world
            .query::<(&Station, &Overcrowding)>()
            .iter(world)
            .map(|(station, pressure)| (station.position.x, pressure.seconds))
            .collect::<Vec<_>>();
        pressures.sort_by(|a, b| a.0.total_cmp(&b.0));
        (
            pressures.into_iter().map(|(_, seconds)| seconds).collect(),
            position,
        )
    }
    let forward = pressure_after_defeat(false, false);
    let reverse = pressure_after_defeat(true, false);
    assert_eq!(forward, reverse);
    assert_eq!(forward.1, Vec2::new(-200.0, 0.0));
    assert!((forward.0[1] - (10.0 + 1.0 / 60.0)).abs() < 0.0001);
    assert!((forward.0[2] - (20.0 + 1.0 / 60.0)).abs() < 0.0001);
    let forward = pressure_after_defeat(false, true);
    let reverse = pressure_after_defeat(true, true);
    assert_eq!(
        forward, reverse,
        "Simultaneous defeats must also select the same station"
    );
    assert_eq!(forward.1, Vec2::new(-200.0, 0.0));
}
#[test]
fn reducing_queue_recovers_pressure_and_pause_freezes_clock_and_countdown() {
    let mut app = fixture();
    action(&mut app, SessionAction::NewGame);
    let station = overcrowd(&mut app);
    run(&mut app, 480);
    action(&mut app, SessionAction::Pause);
    let seconds = app.world().get::<Overcrowding>(station).unwrap().seconds;
    let clock = app.world().resource::<GameClock>().elapsed;
    run(&mut app, 600);
    assert_eq!(
        app.world().get::<Overcrowding>(station).unwrap().seconds,
        seconds
    );
    assert_eq!(app.world().resource::<GameClock>().elapsed, clock);
    app.world_mut()
        .get_mut::<StationQueue>(station)
        .unwrap()
        .passengers
        .clear();
    action(&mut app, SessionAction::Resume);
    run(&mut app, 600);
    assert_eq!(
        app.world().get::<Overcrowding>(station).unwrap().seconds,
        0.0
    );
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Playing
    );
}
#[test]
fn full_overcrowding_sector_keeps_two_seconds_of_simulation_before_defeat() {
    let mut app = fixture();
    action(&mut app, SessionAction::NewGame);
    let station = overcrowd(&mut app);
    app.world_mut()
        .get_mut::<Overcrowding>(station)
        .unwrap()
        .seconds = OVERCROWDING_SECONDS;
    run(&mut app, 60);
    let pressure = app.world().get::<Overcrowding>(station).unwrap();
    assert_eq!(pressure.fraction(), 1.);
    assert!((pressure.seconds - 46.).abs() < 0.01);
    assert!(app.world().resource::<GameResult>().station.is_none());

    action(&mut app, SessionAction::Pause);
    let frozen = app.world().get::<Overcrowding>(station).unwrap().seconds;
    run(&mut app, 300);
    assert_eq!(
        app.world().get::<Overcrowding>(station).unwrap().seconds,
        frozen
    );
    action(&mut app, SessionAction::Resume);
    run(&mut app, 65);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::GameOver
    );
    assert_eq!(app.world().resource::<GameResult>().station, Some(station));
    assert_eq!(
        app.world().get::<Overcrowding>(station).unwrap().fraction(),
        1.
    );
}

#[test]
fn an_actual_train_can_rescue_a_full_sector_but_an_approaching_train_cannot_extend_grace() {
    for arrival_seconds in [1., 2.5] {
        let mut app = fixture();
        action(&mut app, SessionAction::NewGame);
        app.world_mut().resource_mut::<PassengerDemand>().enabled = false;
        let world = app.world_mut();
        let old = world
            .query_filtered::<Entity, With<Station>>()
            .iter(world)
            .collect::<Vec<_>>();
        for entity in old {
            world.despawn(entity);
        }
        let from = world
            .spawn(Station {
                shape: Shape::Circle,
                position: Vec2::ZERO,
            })
            .id();
        let target = world
            .spawn((
                Station {
                    shape: Shape::Square,
                    position: Vec2::new(260., 0.),
                },
                Overcrowding {
                    seconds: OVERCROWDING_SECONDS,
                },
            ))
            .id();
        world
            .get_mut::<StationQueue>(target)
            .unwrap()
            .passengers
            .extend([Passenger::new(Shape::Circle); 7]);
        world.resource_mut::<PassengerStats>().generated = 7;
        world.resource_mut::<Network>().lines[0].stops = vec![from, target];
        run(&mut app, 1);
        let world = app.world_mut();
        let (mut train, leg) = world
            .query::<(&mut Train, &RailLeg)>()
            .single_mut(world)
            .unwrap();
        train.distance = leg.path.length() - crate::game::simulation::TRAIN_SPEED * arrival_seconds;
        train.dwell = 0.;
        let mut motion = world
            .query::<&mut crate::game::simulation::TrainMotion>()
            .single_mut(world)
            .unwrap();
        motion.speed = crate::game::simulation::TRAIN_SPEED;

        run(&mut app, 180);
        if arrival_seconds < OVERCROWDING_GRACE_SECONDS {
            assert_eq!(
                *app.world().resource::<State<GameState>>().get(),
                GameState::Playing
            );
            // Arriving within the rescue window starts individual loading.
            // The queue falls below capacity before all six seats have filled.
            assert!(
                app.world()
                    .get::<StationQueue>(target)
                    .unwrap()
                    .passengers
                    .len()
                    <= 6
            );
            assert!(
                app.world().get::<Overcrowding>(target).unwrap().seconds
                    < OVERCROWDING_DEFEAT_SECONDS
            );
            run(&mut app, 120);
            assert!(app.world().get::<Overcrowding>(target).unwrap().fraction() < 1.);
            run(&mut app, 900);
            assert_eq!(app.world().resource::<PassengerStats>().delivered, 6);
        } else {
            assert_eq!(
                *app.world().resource::<State<GameState>>().get(),
                GameState::GameOver
            );
            assert_eq!(app.world().resource::<GameResult>().station, Some(target));
            assert_eq!(
                app.world()
                    .get::<StationQueue>(target)
                    .unwrap()
                    .passengers
                    .len(),
                7
            );
        }
        let world = app.world_mut();
        let waiting: usize = world
            .query::<&StationQueue>()
            .iter(world)
            .map(|q| q.passengers.len())
            .sum();
        let riding: usize = world
            .query::<&Onboard>()
            .iter(world)
            .map(|q| q.passengers.len())
            .sum();
        assert_eq!(
            world.resource::<PassengerStats>().delivered + (waiting + riding) as u64,
            7
        );
    }
}
#[test]
fn a_train_without_seats_does_not_suspend_overcrowding() {
    let mut app = fixture();
    action(&mut app, SessionAction::NewGame);
    let station = overcrowd(&mut app);
    let world = app.world_mut();
    let mut q = world.query_filtered::<Entity, With<Station>>();
    let target = q.iter(world).find(|e| *e != station).unwrap();
    world.resource_mut::<Network>().lines[0].stops = vec![station, target];
    run(&mut app, 1);
    let world = app.world_mut();
    let mut q = world.query::<(Entity, &mut Train, &RailLeg, &mut Onboard)>();
    let (_, mut train, _, mut onboard) = q.single_mut(world).unwrap();
    train.dwell = 100.0;
    onboard.capacity = 0;
    onboard.passengers.clear();
    // Keep the queue over capacity independently of the initial boarding tick.
    world
        .get_mut::<StationQueue>(station)
        .unwrap()
        .passengers
        .extend([Passenger::new(Shape::Square); 7]);
    let before = world.get::<Overcrowding>(station).unwrap().seconds;
    run(&mut app, 600);
    assert!(app.world().get::<Overcrowding>(station).unwrap().seconds > before + 9.);
}
#[test]
fn restart_clears_result_queues_routes_and_clock_without_duplicate_stations() {
    let mut app = fixture();
    action(&mut app, SessionAction::NewGame);
    let old = overcrowd(&mut app);
    app.world_mut()
        .get_mut::<Overcrowding>(old)
        .unwrap()
        .seconds = OVERCROWDING_DEFEAT_SECONDS;
    run(&mut app, 2);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::GameOver
    );
    for _ in 0..3 {
        app.world_mut()
            .resource_mut::<crate::game::fleet::Fleet>()
            .locomotives = 9;
        app.world_mut()
            .resource_mut::<crate::game::fleet::Fleet>()
            .carriages = 4;
        app.world_mut()
            .resource_mut::<crate::game::progression::WeeklyProgress>()
            .week = 6;
        action(&mut app, SessionAction::NewGame);
        assert_eq!(
            app.world()
                .resource::<crate::game::fleet::Fleet>()
                .locomotives,
            3
        );
        assert_eq!(
            app.world()
                .resource::<crate::game::fleet::Fleet>()
                .carriages,
            0
        );
        assert_eq!(
            app.world()
                .resource::<crate::game::progression::WeeklyProgress>()
                .week,
            1
        );
        assert!(
            app.world()
                .resource::<crate::game::progression::WeeklyProgress>()
                .offers
                .is_none()
        );
        assert_eq!(app.world().resource::<Network>().unlocked, 3);
        assert!(app.world().get_entity(old).is_err());
        assert!(app.world().resource::<GameResult>().station.is_none());
        assert_eq!(app.world().resource::<PassengerStats>().generated, 0);
        assert!(app.world().resource::<GameClock>().elapsed < 0.1);
        assert!(
            app.world()
                .resource::<Network>()
                .lines
                .iter()
                .all(|l| l.stops.is_empty())
        );
        let world = app.world_mut();
        assert_eq!(world.query::<&Station>().iter(world).count(), 3);
        assert!(
            world
                .query::<&StationQueue>()
                .iter(world)
                .all(|q| q.passengers.is_empty())
        );
    }
}
#[test]
fn speed_toggle_scales_simulation_time_and_menu_resume_preserves_session() {
    let mut app = fixture();
    action(&mut app, SessionAction::NewGame);
    action(&mut app, SessionAction::ToggleSpeed);
    let before = app.world().resource::<GameClock>().elapsed;
    run(&mut app, 60);
    assert!((app.world().resource::<GameClock>().elapsed - before - 2.0).abs() < 0.03);
    action(&mut app, SessionAction::Menu);
    let clock = app.world().resource::<GameClock>().elapsed;
    run(&mut app, 120);
    assert_eq!(app.world().resource::<GameClock>().elapsed, clock);
    action(&mut app, SessionAction::Resume);
    run(&mut app, 60);
    assert!(app.world().resource::<GameClock>().elapsed > clock + 1.9);
}
#[test]
fn clock_rolls_days_and_weeks() {
    let mut clock = GameClock::default();
    assert_eq!(clock.time_label(), "SEG  00:00");
    clock.elapsed = 19.999;
    assert_eq!(clock.time_label(), "SEG  23:59");
    clock.elapsed = 20.;
    assert_eq!(clock.time_label(), "TER  00:00");
    clock.elapsed = DAY_SECONDS * 7.0;
    assert_eq!(clock.day(), 8);
    assert_eq!(clock.weekday(), "SEG");
    clock.elapsed = DAY_SECONDS * 1.5;
    assert_eq!(clock.time_label(), "TER  12:00");
}

#[test]
fn map_selection_applies_only_to_a_new_game_and_resume_preserves_the_city() {
    use crate::game::maps::CityMap;
    use crate::game::maps::MapSelection;
    use crate::game::terrain::Terrain;
    let mut app = fixture();
    run(&mut app, 2);
    action(&mut app, SessionAction::NextMap);
    assert_eq!(
        app.world().resource::<MapSelection>().selected,
        CityMap::London
    );
    action(&mut app, SessionAction::NewGame);
    assert_eq!(
        app.world().resource::<MapSelection>().active,
        CityMap::London
    );
    let london = app
        .world()
        .resource::<Terrain>()
        .river
        .as_ref()
        .unwrap()
        .centers
        .clone();
    action(&mut app, SessionAction::NextMap);
    assert_eq!(
        app.world().resource::<MapSelection>().selected,
        CityMap::London
    );
    action(&mut app, SessionAction::Menu);
    action(&mut app, SessionAction::NextMap);
    use crate::game::modes::{GameMode, ModeSelection};
    action(&mut app, SessionAction::SelectMode(GameMode::Endless));
    action(&mut app, SessionAction::Resume);
    assert_eq!(
        app.world().resource::<MapSelection>().active,
        CityMap::London
    );
    assert_eq!(
        app.world()
            .resource::<Terrain>()
            .river
            .as_ref()
            .unwrap()
            .centers,
        london
    );
    for state in [GameState::Paused, GameState::GameOver] {
        app.world_mut()
            .resource_mut::<NextState<GameState>>()
            .set(state);
        run(&mut app, 2);
        action(&mut app, SessionAction::RestartCurrent);
        assert_eq!(
            app.world().resource::<MapSelection>().active,
            CityMap::London
        );
        assert_eq!(
            app.world().resource::<ModeSelection>().active,
            GameMode::Normal
        );
    }
    action(&mut app, SessionAction::Menu);
    action(&mut app, SessionAction::NewGame);
    assert_eq!(
        app.world().resource::<MapSelection>().active,
        CityMap::Paris
    );
    assert_eq!(
        app.world().resource::<ModeSelection>().active,
        GameMode::Endless
    );
    assert_ne!(
        app.world()
            .resource::<Terrain>()
            .river
            .as_ref()
            .unwrap()
            .centers,
        london
    );
    let world = app.world_mut();
    let terrain = world.resource::<Terrain>().clone();
    let mut stations = world.query::<&Station>();
    assert_eq!(stations.iter(world).count(), 3);
    assert!(stations.iter(world).all(|station| {
        terrain.is_land(station.position, crate::game::stations::STATION_RADIUS + 8.)
    }));
}

#[test]
fn london_extreme_requires_unlock_on_city_navigation_and_new_game() {
    use crate::game::{
        maps::{CityMap, MapSelection},
        modes::{GameMode, ModeSelection},
        records::AchievementProgress,
    };
    let mut app = fixture();
    run(&mut app, 2);
    for (city, direction) in [
        (CityMap::Paris, SessionAction::PreviousMap),
        (CityMap::Procedural, SessionAction::NextMap),
    ] {
        app.world_mut().resource_mut::<MapSelection>().selected = city;
        action(&mut app, SessionAction::SelectMode(GameMode::Extreme));
        assert_eq!(
            app.world().resource::<ModeSelection>().selected,
            GameMode::Extreme
        );
        action(&mut app, direction);
        assert_eq!(
            app.world().resource::<MapSelection>().selected,
            CityMap::London
        );
        assert_eq!(
            app.world().resource::<ModeSelection>().selected,
            GameMode::Normal
        );
    }
    app.world_mut().resource_mut::<ModeSelection>().selected = GameMode::Extreme;
    action(&mut app, SessionAction::NewGame);
    assert_eq!(
        app.world().resource::<ModeSelection>().active,
        GameMode::Normal
    );
    action(&mut app, SessionAction::Menu);
    app.world_mut()
        .resource_mut::<AchievementProgress>()
        .london_one_tunnel = true;
    action(&mut app, SessionAction::NextMap);
    action(&mut app, SessionAction::SelectMode(GameMode::Extreme));
    action(&mut app, SessionAction::PreviousMap);
    action(&mut app, SessionAction::NewGame);
    assert_eq!(
        app.world().resource::<ModeSelection>().active,
        GameMode::Extreme
    );
    let mut simulator =
        crate::application::agent::Simulator::with_map_mode(42, CityMap::London, GameMode::Extreme);
    assert_eq!(simulator.observe().mode, GameMode::Extreme);
}

#[test]
fn endless_selection_survives_resume_and_prevents_overcrowding_defeat() {
    use crate::game::modes::GameMode;
    use crate::game::modes::ModeSelection;
    let mut app = fixture();
    run(&mut app, 2);
    action(&mut app, SessionAction::NextMode);
    assert_eq!(
        app.world().resource::<ModeSelection>().selected,
        GameMode::Endless
    );
    action(&mut app, SessionAction::NewGame);
    let station = overcrowd(&mut app);
    run(&mut app, 2300);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Playing
    );
    assert!(app.world().resource::<GameResult>().station.is_none());
    assert_eq!(
        app.world().get::<Overcrowding>(station).unwrap().seconds,
        0.
    );
    assert_eq!(
        app.world()
            .get::<StationQueue>(station)
            .unwrap()
            .passengers
            .len(),
        7
    );
    action(&mut app, SessionAction::Menu);
    app.world_mut()
        .resource_mut::<crate::game::records::AchievementProgress>()
        .london_one_tunnel = true;
    action(&mut app, SessionAction::NextMode);
    action(&mut app, SessionAction::Resume);
    assert_eq!(
        app.world().resource::<ModeSelection>().active,
        GameMode::Endless
    );
    action(&mut app, SessionAction::Menu);
    action(&mut app, SessionAction::NewGame);
    assert_eq!(
        app.world().resource::<ModeSelection>().active,
        GameMode::Extreme
    );
}

#[test]
fn continuing_after_defeat_preserves_queues_and_clears_pressure_without_a_restart() {
    use crate::game::modes::GameMode;
    use crate::game::modes::ModeSelection;
    let mut app = fixture();
    run(&mut app, 2);
    action(&mut app, SessionAction::NewGame);
    let station = overcrowd(&mut app);
    app.world_mut()
        .get_mut::<Overcrowding>(station)
        .unwrap()
        .seconds = OVERCROWDING_DEFEAT_SECONDS;
    run(&mut app, 3);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::GameOver
    );
    let elapsed = app.world().resource::<GameClock>().elapsed;
    action(&mut app, SessionAction::ContinueEndless);
    run(&mut app, 3);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Playing
    );
    assert_eq!(
        app.world().resource::<ModeSelection>().active,
        GameMode::Endless
    );
    assert_eq!(
        app.world()
            .get::<StationQueue>(station)
            .unwrap()
            .passengers
            .len(),
        7
    );
    assert_eq!(
        app.world().get::<Overcrowding>(station).unwrap().seconds,
        0.
    );
    assert!(app.world().resource::<GameResult>().station.is_none());
    assert!(app.world().resource::<GameClock>().elapsed > elapsed);
}

#[test]
fn a_pause_request_cannot_override_a_defeat_reached_in_the_same_frame() {
    let mut app = fixture();
    run(&mut app, 2);
    action(&mut app, SessionAction::NewGame);
    let station = overcrowd(&mut app);
    app.world_mut()
        .get_mut::<Overcrowding>(station)
        .unwrap()
        .seconds = OVERCROWDING_DEFEAT_SECONDS;
    app.world_mut().write_message(SessionAction::Pause);
    run(&mut app, 3);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::GameOver
    );
    assert_eq!(app.world().resource::<GameResult>().station, Some(station));
}

#[test]
fn a_guide_opened_on_the_defeat_frame_returns_to_game_over() {
    let mut app = fixture();
    action(&mut app, SessionAction::NewGame);
    let station = overcrowd(&mut app);
    app.world_mut()
        .get_mut::<Overcrowding>(station)
        .unwrap()
        .seconds = OVERCROWDING_DEFEAT_SECONDS;
    app.world_mut().write_message(SessionAction::OpenGuide);
    run(&mut app, 3);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Guide
    );
    action(&mut app, SessionAction::CloseGuide);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::GameOver
    );
    assert_eq!(app.world().resource::<GameResult>().station, Some(station));
    action(&mut app, SessionAction::Menu);
    action(&mut app, SessionAction::OpenGuide);
    action(&mut app, SessionAction::CloseGuide);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Menu
    );
}

#[test]
fn a_photo_requested_on_the_defeat_frame_returns_to_game_over_after_capture_timeout() {
    let mut app = fixture();
    app.add_plugins(crate::presentation::photo::PhotoPlugin);
    action(&mut app, SessionAction::NewGame);
    let station = overcrowd(&mut app);
    app.world_mut()
        .get_mut::<Overcrowding>(station)
        .unwrap()
        .seconds = OVERCROWDING_DEFEAT_SECONDS;
    app.world_mut().write_message(SessionAction::TakePhoto);
    run(&mut app, 3);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Photo
    );
    let elapsed = app.world().resource::<GameClock>().elapsed;
    // No renderer is installed: exercise the real capture timeout and return path.
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs(11)));
    run(&mut app, 2);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::GameOver
    );
    assert_eq!(app.world().resource::<GameClock>().elapsed, elapsed);
    assert_eq!(app.world().resource::<GameResult>().station, Some(station));
}

#[test]
fn night_preference_survives_new_games_and_is_available_through_modals() {
    let mut app = fixture();
    action(&mut app, SessionAction::ToggleNight);
    assert!(
        app.world()
            .resource::<crate::application::settings::Appearance>()
            .night
    );
    action(&mut app, SessionAction::NewGame);
    action(&mut app, SessionAction::Pause);
    action(&mut app, SessionAction::Menu);
    action(&mut app, SessionAction::Resume);
    action(&mut app, SessionAction::NewGame);
    assert!(
        app.world()
            .resource::<crate::application::settings::Appearance>()
            .night
    );
    app.world_mut()
        .resource_mut::<crate::game::progression::WeeklyProgress>()
        .offers = Some([
        crate::game::progression::Upgrade::Carriage,
        crate::game::progression::Upgrade::Tunnels,
    ]);
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Upgrade);
    run(&mut app, 2);
    action(&mut app, SessionAction::ToggleNight);
    assert!(
        !app.world()
            .resource::<crate::application::settings::Appearance>()
            .night
    );
    assert!(
        app.world()
            .resource::<crate::game::progression::WeeklyProgress>()
            .offers
            .is_some()
    );
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Upgrade
    );
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::GameOver);
    run(&mut app, 2);
    action(&mut app, SessionAction::ToggleNight);
    assert!(
        app.world()
            .resource::<crate::application::settings::Appearance>()
            .night
    );
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::GameOver
    );
}

#[test]
fn guide_freezes_the_city_blocks_commands_and_restores_its_exact_origin() {
    let mut app = fixture();
    run(&mut app, 2);
    action(&mut app, SessionAction::OpenGuide);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Guide
    );
    action(&mut app, SessionAction::CloseGuide);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Menu
    );
    action(&mut app, SessionAction::NewGame);
    run(&mut app, 60);
    action(&mut app, SessionAction::OpenGuide);
    let elapsed = app.world().resource::<GameClock>().elapsed;
    let stations = app
        .world_mut()
        .query::<&Station>()
        .iter(app.world())
        .count();
    run(&mut app, 180);
    action(&mut app, SessionAction::NewGame);
    action(&mut app, SessionAction::Resume);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Guide
    );
    assert_eq!(app.world().resource::<GameClock>().elapsed, elapsed);
    assert_eq!(
        app.world_mut()
            .query::<&Station>()
            .iter(app.world())
            .count(),
        stations
    );
    for _ in 0..8 {
        action(&mut app, SessionAction::GuidePage(true));
    }
    assert_eq!(
        app.world()
            .resource::<crate::application::guide::Guide>()
            .page,
        crate::application::guide::PAGES.len() - 1
    );
    for _ in 0..8 {
        action(&mut app, SessionAction::GuidePage(false));
    }
    assert_eq!(
        app.world()
            .resource::<crate::application::guide::Guide>()
            .page,
        0
    );
    action(&mut app, SessionAction::CloseGuide);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Playing
    );
    action(&mut app, SessionAction::Pause);
    action(&mut app, SessionAction::OpenGuide);
    action(&mut app, SessionAction::CloseGuide);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Paused
    );
}

#[test]
fn guide_preserves_defeat_and_cannot_bypass_a_weekly_reward() {
    let mut app = fixture();
    run(&mut app, 2);
    action(&mut app, SessionAction::NewGame);
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::GameOver);
    run(&mut app, 2);
    action(&mut app, SessionAction::OpenGuide);
    action(&mut app, SessionAction::CloseGuide);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::GameOver
    );
    action(&mut app, SessionAction::NewGame);
    app.world_mut()
        .resource_mut::<crate::game::progression::WeeklyProgress>()
        .offers = Some([
        crate::game::progression::Upgrade::Carriage,
        crate::game::progression::Upgrade::Tunnels,
    ]);
    action(&mut app, SessionAction::OpenGuide);
    assert_ne!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Guide
    );
    assert!(
        app.world()
            .resource::<crate::game::progression::WeeklyProgress>()
            .offers
            .is_some()
    );
}

#[test]
fn london_achievement_only_signals_a_change_when_first_earned() {
    use crate::game::{
        maps::{CityMap, MapSelection},
        records::{AchievementProgress, RecordsPlugin},
    };
    let mut app = fixture();
    app.add_plugins(RecordsPlugin);
    app.world_mut().resource_mut::<MapSelection>().selected = CityMap::London;
    action(&mut app, SessionAction::NewGame);
    app.world_mut().resource_mut::<PassengerStats>().delivered = 1000;
    run(&mut app, 1);
    let earned = app.world().resource_ref::<AchievementProgress>();
    assert!(earned.london_one_tunnel);
    let changed = earned.last_changed();
    run(&mut app, 3);
    assert_eq!(
        app.world()
            .resource_ref::<AchievementProgress>()
            .last_changed(),
        changed
    );
}

#[test]
fn session_transitions_commit_the_latest_score_before_resetting_or_changing_its_owner() {
    use crate::game::maps::CityMap;
    use crate::game::maps::MapSelection;
    use crate::game::modes::GameMode;
    use crate::game::modes::ModeSelection;
    use crate::game::records::Records;
    use crate::game::records::RecordsPlugin;
    let mut app = fixture();
    app.add_plugins(RecordsPlugin);
    action(&mut app, SessionAction::NewGame);
    app.world_mut()
        .resource_mut::<crate::game::records::AchievementProgress>()
        .london_one_tunnel = true;
    // No update between this delivery and the restart request: the normal
    // PostUpdate recorder has not yet had a chance to see the score.
    app.world_mut().resource_mut::<PassengerStats>().delivered = 777;
    app.world_mut().resource_mut::<MapSelection>().selected = CityMap::London;
    app.world_mut().resource_mut::<ModeSelection>().selected = GameMode::Extreme;
    action(&mut app, SessionAction::NewGame);
    assert_eq!(
        app.world()
            .resource::<Records>()
            .best(CityMap::Procedural, GameMode::Normal),
        Some(777)
    );
    assert_eq!(
        app.world()
            .resource::<Records>()
            .best(CityMap::London, GameMode::Extreme),
        Some(0)
    );
    assert_eq!(app.world().resource::<PassengerStats>().delivered, 0);
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::GameOver);
    run(&mut app, 2);
    app.world_mut().resource_mut::<PassengerStats>().delivered = 888;
    action(&mut app, SessionAction::ContinueEndless);
    assert_eq!(
        app.world()
            .resource::<Records>()
            .best(CityMap::London, GameMode::Extreme),
        Some(888)
    );
    app.world_mut().resource_mut::<PassengerStats>().delivered = 999;
    action(&mut app, SessionAction::Menu);
    assert_eq!(
        app.world()
            .resource::<Records>()
            .best(CityMap::London, GameMode::Extreme),
        Some(888)
    );
}

#[test]
fn desktop_focus_loss_pauses_and_regaining_focus_preserves_manual_pause() {
    use bevy::window::PrimaryWindow;
    let mut app = fixture();
    app.add_plugins(crate::platform::focus::FocusPausePlugin);
    let window = app
        .world_mut()
        .spawn((
            Window {
                focused: true,
                ..default()
            },
            PrimaryWindow,
        ))
        .id();
    action(&mut app, SessionAction::NewGame);
    run(&mut app, 30);
    app.world_mut().get_mut::<Window>(window).unwrap().focused = false;
    run(&mut app, 2);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Paused
    );
    let elapsed = app.world().resource::<GameClock>().elapsed;
    run(&mut app, 120);
    assert_eq!(app.world().resource::<GameClock>().elapsed, elapsed);
    app.world_mut().get_mut::<Window>(window).unwrap().focused = true;
    run(&mut app, 30);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Paused
    );
    assert_eq!(app.world().resource::<GameClock>().elapsed, elapsed);
    action(&mut app, SessionAction::Resume);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Playing
    );
    assert!(app.world().resource::<GameClock>().elapsed > elapsed);
    action(&mut app, SessionAction::Pause);
    app.world_mut().get_mut::<Window>(window).unwrap().focused = false;
    run(&mut app, 2);
    app.world_mut().get_mut::<Window>(window).unwrap().focused = true;
    run(&mut app, 2);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Paused
    );
}

#[test]
fn daily_history_freezes_with_the_session_survives_endless_and_resets_for_new_game() {
    use crate::game::statistics::SessionHistory;
    use crate::game::statistics::StatisticsPlugin;
    let mut app = fixture();
    app.add_plugins(StatisticsPlugin);
    action(&mut app, SessionAction::NewGame);
    app.world_mut().resource_mut::<PassengerDemand>().enabled = false;
    app.world_mut().resource_mut::<PassengerStats>().delivered = 8;
    app.world_mut().resource_mut::<GameClock>().elapsed = DAY_SECONDS + 1.;
    action(&mut app, SessionAction::Pause);
    let before = app.world().resource::<SessionHistory>().days.clone();
    run(&mut app, 30);
    assert_eq!(app.world().resource::<SessionHistory>().days, before);
    assert_eq!(before.last().unwrap().delivered, 8);
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::GameOver);
    run(&mut app, 2);
    action(&mut app, SessionAction::ContinueEndless);
    assert_eq!(app.world().resource::<SessionHistory>().days.len(), 2);
    assert_eq!(
        app.world()
            .resource::<SessionHistory>()
            .days
            .last()
            .unwrap()
            .delivered,
        8
    );
    action(&mut app, SessionAction::NewGame);
    let history = app.world().resource::<SessionHistory>();
    assert_eq!(history.days.len(), 1);
    assert_eq!(history.days[0].day, 1);
    assert_eq!(history.days[0].delivered, 0);
    assert_eq!(history.peak_station_queue, 0);
}

#[test]
fn statistics_modal_freezes_and_restores_play_pause_and_defeat_without_bypassing_rewards() {
    use crate::game::statistics::StatisticsPlugin;
    let mut app = fixture();
    app.add_plugins(StatisticsPlugin);
    action(&mut app, SessionAction::OpenStatistics);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Menu
    );
    action(&mut app, SessionAction::NewGame);
    for origin in [GameState::Playing, GameState::Paused, GameState::GameOver] {
        app.world_mut()
            .resource_mut::<NextState<GameState>>()
            .set(origin);
        run(&mut app, 2);
        action(&mut app, SessionAction::OpenStatistics);
        assert_eq!(
            *app.world().resource::<State<GameState>>().get(),
            GameState::Statistics
        );
        let metric = app
            .world()
            .resource::<crate::application::statistics::StatisticsView>()
            .metric;
        action(&mut app, SessionAction::NextStatistic);
        assert_eq!(
            app.world()
                .resource::<crate::application::statistics::StatisticsView>()
                .metric,
            metric.next()
        );
        action(&mut app, SessionAction::PreviousStatistic);
        assert_eq!(
            app.world()
                .resource::<crate::application::statistics::StatisticsView>()
                .metric,
            metric
        );
        let enabled = app
            .world()
            .resource::<crate::application::statistics::StatisticsView>()
            .enabled[metric.index()];
        let previous_series = app
            .world()
            .resource::<crate::application::statistics::StatisticsView>()
            .enabled;
        let mut expected_series = previous_series;
        expected_series[metric.index()] = !enabled;
        action(&mut app, SessionAction::ToggleStatistic(metric));
        assert_eq!(
            app.world()
                .resource::<crate::application::statistics::StatisticsView>()
                .enabled,
            expected_series
        );
        assert_eq!(
            app.world()
                .resource::<crate::application::statistics::StatisticsView>()
                .enabled[metric.index()],
            !enabled
        );
        action(&mut app, SessionAction::ToggleStatistic(metric));
        assert_eq!(
            app.world()
                .resource::<crate::application::statistics::StatisticsView>()
                .enabled[metric.index()],
            enabled
        );
        assert_eq!(
            app.world()
                .resource::<crate::application::statistics::StatisticsView>()
                .enabled,
            previous_series
        );
        let clock = app.world().resource::<GameClock>().elapsed;
        let generated = app.world().resource::<PassengerStats>().generated;
        action(&mut app, SessionAction::NewGame);
        action(&mut app, SessionAction::Resume);
        run(&mut app, 60);
        assert_eq!(app.world().resource::<GameClock>().elapsed, clock);
        assert_eq!(
            app.world().resource::<PassengerStats>().generated,
            generated
        );
        assert_eq!(
            *app.world().resource::<State<GameState>>().get(),
            GameState::Statistics
        );
        action(&mut app, SessionAction::CloseStatistics);
        assert_eq!(*app.world().resource::<State<GameState>>().get(), origin);
    }
    action(&mut app, SessionAction::NewGame);
    app.world_mut()
        .resource_mut::<crate::game::progression::WeeklyProgress>()
        .offers = Some([
        crate::game::progression::Upgrade::Carriage,
        crate::game::progression::Upgrade::Tunnels,
    ]);
    action(&mut app, SessionAction::OpenStatistics);
    assert_ne!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Statistics
    );
}
#[test]
fn opening_statistics_during_a_defeat_retains_the_game_over_return_state() {
    let mut app = fixture();
    action(&mut app, SessionAction::NewGame);
    let station = overcrowd(&mut app);
    app.world_mut()
        .get_mut::<Overcrowding>(station)
        .unwrap()
        .seconds = OVERCROWDING_DEFEAT_SECONDS;
    app.world_mut().write_message(SessionAction::OpenStatistics);
    run(&mut app, 3);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Statistics
    );
    action(&mut app, SessionAction::CloseStatistics);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::GameOver
    );
    assert_eq!(app.world().resource::<GameResult>().station, Some(station));
}

#[test]
fn network_statistics_follow_carriages_closed_routes_and_clean_restarts() {
    use crate::game::fleet::FleetCommand;
    use crate::game::fleet::FleetPlugin;
    use crate::game::statistics::GraphMetric;
    use crate::game::statistics::SessionHistory;
    use crate::game::statistics::StatisticsPlugin;
    let mut app = fixture();
    app.add_plugins((StatisticsPlugin, FleetPlugin));
    action(&mut app, SessionAction::NewGame);
    app.world_mut().resource_mut::<PassengerDemand>().enabled = false;
    let world = app.world_mut();
    let ids = world
        .query_filtered::<Entity, With<Station>>()
        .iter(world)
        .collect::<Vec<_>>();
    for ((entity, position), shape) in ids
        .iter()
        .zip([Vec2::ZERO, Vec2::new(130., 0.), Vec2::new(130., 130.)])
        .zip([Shape::Circle, Shape::Triangle, Shape::Square])
    {
        let mut station = world.get_mut::<Station>(*entity).unwrap();
        station.position = position;
        station.shape = shape;
    }
    world.resource_mut::<Network>().lines[0].stops = ids.clone();
    run(&mut app, 2);
    let sample = *app
        .world()
        .resource::<SessionHistory>()
        .days
        .last()
        .unwrap();
    assert_eq!(sample.stations, 3);
    assert_eq!(sample.capacity, 6);
    assert_eq!(sample.riding, 0);
    assert!((sample.track_length - 260.).abs() < 0.01);
    app.world_mut()
        .get_mut::<StationQueue>(ids[0])
        .unwrap()
        .passengers
        .extend([Passenger::new(Shape::Square); 2]);
    app.world_mut().resource_mut::<PassengerStats>().generated = 2;
    run(&mut app, 55);
    assert_eq!(
        app.world()
            .resource::<SessionHistory>()
            .value(0, GraphMetric::UsedCapacity),
        2.
    );
    app.world_mut()
        .resource_mut::<crate::game::fleet::Fleet>()
        .carriages = 1;
    app.world_mut().write_message(FleetCommand::Attach(0));
    run(&mut app, 2);
    assert_eq!(
        app.world()
            .resource::<SessionHistory>()
            .value(0, GraphMetric::Capacity),
        12.
    );
    app.world_mut().resource_mut::<Network>().lines[0].closed = true;
    run(&mut app, 2);
    let length = app
        .world()
        .resource::<SessionHistory>()
        .value(0, GraphMetric::TrackLength);
    assert!((length - (260. + Vec2::new(130., 130.).length() as f64)).abs() < 0.01);
    action(&mut app, SessionAction::NewGame);
    let sample = *app
        .world()
        .resource::<SessionHistory>()
        .days
        .last()
        .unwrap();
    assert_eq!(sample.capacity, 0);
    assert_eq!(sample.riding, 0);
    assert_eq!(sample.track_length, 0.);
}

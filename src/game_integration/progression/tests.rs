//! Real schedule checks for rewards, fleet limits and stock conservation.
use super::*;
use crate::{
    application::session::{SessionAction, SessionPlugin},
    game::{
        fleet::{FleetCommand, FleetPlugin, RollingStock},
        passengers::{
            Onboard, Passenger, PassengerDemand, PassengerStats, PassengersPlugin, StationQueue,
        },
        simulation::{SimulationPlugin, Train},
        state::{GameState, GameStatePlugin},
        stations::{Shape, Station},
        terrain::TunnelBudget,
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
        FleetPlugin,
        ProgressionPlugin,
    ))
    .init_resource::<Network>()
    .add_plugins((
        crate::presentation::interaction::InteractionPlugin,
        crate::presentation::keyboard::KeyboardActionsPlugin,
    ))
    .init_resource::<crate::game::stations::CityGenerator>()
    .init_resource::<crate::game::terrain::Terrain>()
    .insert_state(GameState::Playing)
    .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
        1.0 / 60.0,
    )));
    app.world_mut().resource_mut::<PassengerDemand>().enabled = false;
    let ids = [
        (Shape::Circle, Vec2::ZERO),
        (Shape::Triangle, Vec2::new(130.0, 0.0)),
        (Shape::Square, Vec2::new(200.0, 130.0)),
    ]
    .map(|(shape, position)| app.world_mut().spawn(Station { shape, position }).id());
    (app, ids)
}
fn run(app: &mut App, n: usize) {
    for _ in 0..n {
        app.update();
    }
}
fn count(app: &mut App) -> usize {
    let world = app.world_mut();
    world.query::<&Train>().iter(world).count()
}
#[test]
fn week_grants_one_locomotive_then_freezes_until_exactly_one_choice_is_made() {
    let (mut app, _) = fixture();
    app.world_mut().resource_mut::<GameClock>().elapsed = WEEK_SECONDS - 0.001;
    run(&mut app, 3);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Upgrade
    );
    assert_eq!(app.world().resource::<Fleet>().locomotives, 4);
    let offers = app.world().resource::<WeeklyProgress>().offers.unwrap();
    assert_ne!(offers[0], offers[1]);
    let elapsed = app.world().resource::<GameClock>().elapsed;
    run(&mut app, 300);
    assert_eq!(app.world().resource::<GameClock>().elapsed, elapsed);
    assert_eq!(app.world().resource::<Fleet>().locomotives, 4);
    app.world_mut()
        .write_message(SessionAction::ChooseUpgrade(0));
    run(&mut app, 2);
    assert!(app.world().resource::<WeeklyProgress>().locomotive_pending);
    app.world_mut()
        .write_message(SessionAction::AcknowledgeLocomotive);
    app.world_mut()
        .write_message(SessionAction::ChooseUpgrade(99));
    run(&mut app, 2);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Upgrade
    );
    app.world_mut().resource_mut::<WeeklyProgress>().offers =
        Some([Upgrade::Carriage, Upgrade::Tunnels]);
    app.world_mut()
        .write_message(SessionAction::ChooseUpgrade(0));
    app.world_mut()
        .write_message(SessionAction::ChooseUpgrade(0));
    run(&mut app, 3);
    assert_eq!(app.world().resource::<Fleet>().carriages, 1);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Playing
    );
    app.world_mut().resource_mut::<GameClock>().elapsed = WEEK_SECONDS * 2.0 - 0.001;
    run(&mut app, 3);
    assert_eq!(app.world().resource::<WeeklyProgress>().week, 3);
    assert_eq!(app.world().resource::<Fleet>().locomotives, 5);
}
#[test]
fn each_upgrade_changes_only_its_resource_and_cannot_be_claimed_twice() {
    for choice in [
        Upgrade::Line,
        Upgrade::Carriage,
        Upgrade::Tunnels,
        Upgrade::Interchange,
    ] {
        let mut weekly = WeeklyProgress::seeded(42);
        weekly.offers = Some([choice, Upgrade::Tunnels]);
        let mut fleet = Fleet::default();
        let mut network = Network::default();
        let mut tunnels = TunnelBudget::default();
        let mut interchanges = crate::game::interchanges::InterchangeStock::default();
        assert!(weekly.choose(0, &mut fleet, &mut network, &mut tunnels, &mut interchanges));
        assert!(!weekly.choose(0, &mut fleet, &mut network, &mut tunnels, &mut interchanges));
        assert_eq!(
            interchanges.total,
            usize::from(choice == Upgrade::Interchange)
        );
        assert_eq!(
            network.unlocked,
            if choice == Upgrade::Line { 4 } else { 3 }
        );
        assert_eq!(fleet.carriages, usize::from(choice == Upgrade::Carriage));
        assert_eq!(
            tunnels.total,
            if choice == Upgrade::Tunnels { 5 } else { 3 }
        );
    }
}
#[test]
fn automatic_and_manual_assignment_never_exceed_fleet_stock() {
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<Fleet>().locomotives = 1;
    app.world_mut().resource_mut::<Network>().lines[0].stops = vec![ids[0], ids[1]];
    app.world_mut().resource_mut::<Network>().lines[1].stops = vec![ids[1], ids[2]];
    run(&mut app, 10);
    assert_eq!(count(&mut app), 1);
    for _ in 0..4 {
        app.world_mut().write_message(FleetCommand::Deploy(0));
    }
    run(&mut app, 2);
    assert_eq!(count(&mut app), 1);
    app.world_mut().resource_mut::<Fleet>().locomotives = 2;
    run(&mut app, 2);
    assert_eq!(count(&mut app), 2);
}
#[test]
fn attaching_a_carriage_adds_six_seats_and_recovery_returns_every_resource() {
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<Network>().lines[0].stops = ids.to_vec();
    app.world_mut().resource_mut::<Fleet>().carriages = 1;
    run(&mut app, 3);
    app.world_mut().write_message(FleetCommand::Attach(0));
    run(&mut app, 2);
    let world = app.world_mut();
    assert_eq!(
        world.query::<&Onboard>().single(world).unwrap().capacity,
        12
    );
    assert_eq!(
        world
            .query::<&RollingStock>()
            .single(world)
            .unwrap()
            .carriages,
        1
    );
    world
        .get_mut::<StationQueue>(ids[0])
        .unwrap()
        .passengers
        .extend([Passenger::new(Shape::Square); 10]);
    world.resource_mut::<PassengerStats>().generated = 10;
    run(&mut app, 55);
    app.world_mut().write_message(FleetCommand::Recall(0));
    run(&mut app, 2);
    assert_eq!(count(&mut app), 1);
    run(&mut app, 150);
    assert_eq!(count(&mut app), 0);
    assert_eq!(
        app.world()
            .resource::<crate::game::fleet::FleetUsage>()
            .carriages_free,
        1
    );
    let world = app.world_mut();
    let queued: usize = world
        .query::<&StationQueue>()
        .iter(world)
        .map(|q| q.passengers.len())
        .sum();
    assert_eq!(
        queued as u64 + world.resource::<PassengerStats>().delivered,
        10
    );
    app.world_mut().write_message(FleetCommand::Deploy(0));
    run(&mut app, 3);
    assert_eq!(count(&mut app), 1);
}
#[test]
fn stock_assignment_while_paused_supports_long_trains_and_respects_inventory() {
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<Network>().lines[0].stops = ids.to_vec();
    run(&mut app, 3);
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Paused);
    run(&mut app, 2);
    app.world_mut().resource_mut::<Fleet>().carriages = 10;
    for _ in 0..12 {
        app.world_mut().write_message(FleetCommand::Attach(0));
    }
    run(&mut app, 2);
    let world = app.world_mut();
    assert_eq!(
        world
            .query::<&RollingStock>()
            .single(world)
            .unwrap()
            .carriages,
        10
    );
    assert_eq!(
        world.query::<&Onboard>().single(world).unwrap().capacity,
        6 * (1 + 10)
    );
    assert_eq!(
        world
            .resource::<crate::game::fleet::FleetUsage>()
            .carriages_free,
        10 - 10
    );
}
#[test]
fn seven_lines_is_the_limit_and_unavailable_line_is_not_offered() {
    let (mut app, _) = fixture();
    app.world_mut().resource_mut::<Network>().unlocked = MAX_LINES;
    app.world_mut().resource_mut::<GameClock>().elapsed = WEEK_SECONDS;
    run(&mut app, 3);
    assert!(
        app.world()
            .resource::<WeeklyProgress>()
            .offers
            .unwrap()
            .iter()
            .all(|u| *u != Upgrade::Line)
    );
}

#[test]
fn normal_clock_reaches_the_first_reward_after_seven_full_days() {
    let (mut app, _) = fixture();
    run(&mut app, 8399);
    assert_eq!(app.world().resource::<WeeklyProgress>().week, 1);
    assert!(app.world().resource::<WeeklyProgress>().offers.is_none());
    run(&mut app, 12);
    assert_eq!(app.world().resource::<WeeklyProgress>().week, 2);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Upgrade
    );
    assert!((app.world().resource::<GameClock>().elapsed - WEEK_SECONDS).abs() < 0.03);
}
#[test]
fn defeat_at_week_boundary_takes_priority_over_weekly_rewards() {
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<GameClock>().elapsed = WEEK_SECONDS - 0.001;
    app.world_mut()
        .get_mut::<StationQueue>(ids[0])
        .unwrap()
        .passengers
        .extend([Passenger::new(Shape::Square); 7]);
    app.world_mut()
        .get_mut::<crate::game::state::Overcrowding>(ids[0])
        .unwrap()
        .seconds = crate::game::state::OVERCROWDING_DEFEAT_SECONDS;
    run(&mut app, 3);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::GameOver
    );
    assert_eq!(app.world().resource::<Fleet>().locomotives, 3);
    assert!(app.world().resource::<WeeklyProgress>().offers.is_none());
}
#[test]
fn carriage_history_follows_the_same_rounded_track_at_fixed_distance() {
    let path = crate::game::geometry::TrackPath::between(Vec2::ZERO, Vec2::new(300.0, 120.0));
    let mut trail = crate::game::fleet::TrainTrail::default();
    let (p, a) = path.sample(0.0);
    trail.record(0.0, p, a);
    for i in 1..=200 {
        let (p, a) = path.sample(i as f32);
        trail.record(1.0, p, a);
    }
    let (p, a) = trail.pose(31.0, Vec2::ZERO, 0.0);
    let expected = path.sample(169.0);
    assert!(p.distance(expected.0) < 0.05);
    assert!((a - expected.1).abs() < 0.1);
}

#[test]
fn long_train_retains_the_trail_for_every_carriage_through_a_curve() {
    let path = crate::game::geometry::TrackPath::between(Vec2::ZERO, Vec2::new(600., 300.));
    let mut trail = crate::game::fleet::TrainTrail::default();
    for i in 0..=650 {
        let (point, angle) = path.sample(i as f32);
        trail.record_for_carriages(if i == 0 { 0. } else { 1. }, point, angle, 10);
    }
    for carriage in 1..=10 {
        let offset = carriage as f32 * crate::game::fleet::CARRIAGE_SPACING;
        let actual = trail.pose(offset, Vec2::ZERO, 0.);
        let expected = path.sample(650. - offset);
        assert!(actual.0.distance(expected.0) < 0.05);
        assert!((actual.1 - expected.1).abs() < 0.1);
    }
}

#[test]
fn endless_reward_counts_deliveries_without_a_second_queue_penalty() {
    use crate::game::modes::{Efficiency, GameMode, ModeSelection};
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<ModeSelection>().active = GameMode::Endless;
    app.world_mut().resource_mut::<PassengerStats>().delivered = 4;
    app.world_mut().resource_mut::<PassengerStats>().generated = 11;
    app.world_mut()
        .get_mut::<StationQueue>(ids[0])
        .unwrap()
        .passengers
        .extend([Passenger::new(Shape::Square); 7]);
    run(&mut app, 3);
    assert_eq!(app.world().resource::<Efficiency>().per_day(), 4.);
    assert!(app.world().resource::<WeeklyProgress>().offers.is_none());
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Paused);
    run(&mut app, 2);
    let frozen = app.world().resource::<Efficiency>().per_day();
    run(&mut app, 120);
    assert_eq!(app.world().resource::<Efficiency>().per_day(), frozen);
    app.world_mut()
        .get_mut::<StationQueue>(ids[0])
        .unwrap()
        .passengers
        .clear();
    app.world_mut().resource_mut::<PassengerStats>().delivered += 7;
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Playing);
    run(&mut app, 3);
    assert_eq!(app.world().resource::<Efficiency>().rewards, 1);
    assert!(app.world().resource::<WeeklyProgress>().offers.is_some());
}

#[test]
fn pause_and_menu_inputs_cannot_dismiss_a_pending_weekly_choice() {
    let (mut app, _) = fixture();
    run(&mut app, 1);
    app.world_mut().resource_mut::<GameClock>().elapsed = WEEK_SECONDS - 0.001;
    app.world_mut().write_message(SessionAction::Pause);
    run(&mut app, 2);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Upgrade
    );
    app.world_mut().write_message(SessionAction::Menu);
    run(&mut app, 2);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Upgrade
    );
    assert!(app.world().resource::<WeeklyProgress>().offers.is_some());
    assert_eq!(app.world().resource::<Fleet>().locomotives, 4);
}

#[test]
fn london_endless_interchanges_use_the_calendar_week_and_respect_the_offer_limit() {
    use crate::game::{
        maps::{CityMap, MapSelection},
        modes::{GameMode, ModeSelection},
    };
    for (elapsed, chosen, eligible) in [
        (WEEK_SECONDS, 0, false),
        (2. * WEEK_SECONDS, 0, true),
        (3. * WEEK_SECONDS, 2, false),
    ] {
        let mut appeared = false;
        for seed in 0..16 {
            let (mut app, _) = fixture();
            app.world_mut().resource_mut::<ModeSelection>().active = GameMode::Endless;
            app.world_mut().resource_mut::<MapSelection>().active = CityMap::London;
            let mut weekly = WeeklyProgress::seeded(seed);
            weekly.chosen[Upgrade::Interchange.index()] = chosen;
            app.insert_resource(weekly);
            app.world_mut().resource_mut::<GameClock>().elapsed = elapsed;
            run(&mut app, 3);
            assert!(app.world().resource::<WeeklyProgress>().offers.is_none());
            app.world_mut().resource_mut::<PassengerStats>().delivered = 28;
            run(&mut app, 3);
            appeared |= app
                .world()
                .resource::<WeeklyProgress>()
                .offers
                .unwrap()
                .contains(&Upgrade::Interchange);
        }
        assert_eq!(appeared, eligible);
    }
}

#[test]
fn endless_rewards_require_efficiency_instead_of_elapsed_weeks() {
    use crate::game::modes::Efficiency;
    use crate::game::modes::GameMode;
    use crate::game::modes::ModeSelection;
    let (mut app, _) = fixture();
    app.world_mut().resource_mut::<ModeSelection>().active = GameMode::Endless;
    app.world_mut().resource_mut::<GameClock>().elapsed = WEEK_SECONDS * 3.;
    run(&mut app, 3);
    assert!(app.world().resource::<WeeklyProgress>().offers.is_none());
    assert_eq!(app.world().resource::<Fleet>().locomotives, 3);
    app.world_mut().resource_mut::<PassengerStats>().delivered = 28;
    app.world_mut().resource_mut::<PassengerStats>().generated = 28;
    run(&mut app, 3);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Upgrade
    );
    assert_eq!(app.world().resource::<Efficiency>().per_day(), 8.);
    assert_eq!(app.world().resource::<Efficiency>().next_target(), 10.);
    assert_eq!(app.world().resource::<Fleet>().locomotives, 4);
    let frozen = app.world().resource::<GameClock>().elapsed;
    run(&mut app, 120);
    assert_eq!(app.world().resource::<GameClock>().elapsed, frozen);
    assert_eq!(app.world().resource::<Fleet>().locomotives, 4);
    app.world_mut()
        .write_message(SessionAction::AcknowledgeLocomotive);
    app.world_mut()
        .write_message(SessionAction::ChooseUpgrade(0));
    run(&mut app, 3);
    assert!(app.world().resource::<WeeklyProgress>().offers.is_none());
    assert_eq!(app.world().resource::<Fleet>().locomotives, 4);
    app.world_mut().resource_mut::<GameClock>().elapsed += WEEK_SECONDS + 1.;
    run(&mut app, 3);
    assert_eq!(app.world().resource::<Efficiency>().per_day(), 0.);
    assert_eq!(app.world().resource::<Efficiency>().rewards, 1);
}

#[test]
fn extreme_keeps_weekly_budgets_and_can_continue_in_endless_after_defeat() {
    use crate::game::modes::GameMode;
    use crate::game::modes::ModeSelection;
    use crate::game::state::OVERCROWDING_DEFEAT_SECONDS;
    use crate::game::state::Overcrowding;
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<ModeSelection>().active = GameMode::Extreme;
    app.world_mut().resource_mut::<GameClock>().elapsed = WEEK_SECONDS - 0.001;
    run(&mut app, 3);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Upgrade
    );
    assert_eq!(app.world().resource::<Fleet>().locomotives, 4);
    app.world_mut()
        .write_message(SessionAction::AcknowledgeLocomotive);
    app.world_mut()
        .write_message(SessionAction::ChooseUpgrade(0));
    run(&mut app, 3);
    app.world_mut()
        .get_mut::<StationQueue>(ids[0])
        .unwrap()
        .passengers
        .extend([Passenger::new(Shape::Square); 7]);
    app.world_mut().resource_mut::<PassengerStats>().generated = 7;
    app.world_mut()
        .get_mut::<Overcrowding>(ids[0])
        .unwrap()
        .seconds = OVERCROWDING_DEFEAT_SECONDS;
    run(&mut app, 3);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Playing
    );
    // The weekly choice guarantees at least five seconds to recover a full station.
    run(&mut app, 300);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::GameOver
    );
    app.world_mut()
        .write_message(SessionAction::ContinueEndless);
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
            .get::<StationQueue>(ids[0])
            .unwrap()
            .passengers
            .len(),
        7
    );
}

#[test]
fn osaka_selects_fleet_then_upgrade_without_advancing_the_week_twice() {
    let (mut app, _) = fixture();
    app.insert_resource(crate::game::maps::MapSelection {
        active: crate::game::maps::CityMap::Osaka,
        selected: crate::game::maps::CityMap::Osaka,
    });
    app.world_mut().resource_mut::<GameClock>().elapsed = WEEK_SECONDS - 0.001;
    run(&mut app, 3);
    assert_eq!(app.world().resource::<Fleet>().locomotives, 3);
    assert_eq!(
        app.world().resource::<WeeklyProgress>().offers,
        Some([Upgrade::Locomotives, Upgrade::Shinkansen])
    );
    let elapsed = app.world().resource::<GameClock>().elapsed;
    app.world_mut()
        .write_message(SessionAction::ChooseUpgrade(1));
    run(&mut app, 3);
    assert_eq!(app.world().resource::<Fleet>().locomotives, 4);
    assert_eq!(app.world().resource::<Fleet>().shinkansens, 1);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Upgrade
    );
    assert_eq!(app.world().resource::<GameClock>().elapsed, elapsed);
    assert!(
        app.world()
            .resource::<WeeklyProgress>()
            .pending_upgrades
            .is_none()
    );
    app.world_mut()
        .write_message(SessionAction::ChooseUpgrade(0));
    run(&mut app, 3);
    assert!(app.world().resource::<WeeklyProgress>().offers.is_none());
    assert_eq!(app.world().resource::<Fleet>().locomotives, 4);
}

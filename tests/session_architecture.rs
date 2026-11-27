//! Application behavior through the public, device-free entry point.
use bevy::{prelude::*, time::TimeUpdateStrategy};
use mini_metro::{
    application::session::SessionAction,
    build_headless_app,
    game::{
        fleet::StockReservations,
        maps::{CityMap, MapSelection},
        modes::{GameMode, ModeSelection},
        network::Network,
        passengers::{Onboard, Passenger, PassengerDemand, PassengerStats, StationQueue},
        state::{GameClock, GameState, SessionStatus},
        stations::{Shape, Station},
        terrain::Terrain,
    },
    presentation::{
        interaction::InteractionPlugin,
        vehicle_input::{VehicleDrag, VehicleDragState, VehicleSource},
    },
};
use std::time::Duration;

fn fixture() -> App {
    let mut app = build_headless_app();
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
        1. / 60.,
    )));
    app.update();
    app
}

fn run(app: &mut App, frames: usize) {
    for _ in 0..frames {
        app.update();
    }
}

#[test]
fn passengers_over_capacity_transfer_and_arrive_without_presentation_or_devices() {
    let mut app = fixture();
    assert!(!app.world().contains_resource::<ButtonInput<KeyCode>>());
    assert!(!app.world().contains_resource::<AssetServer>());
    assert_eq!(
        app.world_mut().query::<&Window>().iter(app.world()).count(),
        0
    );
    app.world_mut().write_message(SessionAction::NewGame);
    run(&mut app, 2);
    let world = app.world_mut();
    let old = world
        .query_filtered::<Entity, With<Station>>()
        .iter(world)
        .collect::<Vec<_>>();
    for entity in old {
        world.despawn(entity);
    }
    world.resource_mut::<PassengerDemand>().enabled = false;
    world.resource_mut::<Terrain>().river = None;
    let origin = world
        .spawn(Station {
            shape: Shape::Circle,
            position: Vec2::new(-65., 0.),
        })
        .id();
    let interchange = world
        .spawn(Station {
            shape: Shape::Triangle,
            position: Vec2::ZERO,
        })
        .id();
    let destination = world
        .spawn(Station {
            shape: Shape::Square,
            position: Vec2::new(65., 0.),
        })
        .id();
    world.resource_mut::<Network>().lines[0].stops = vec![origin, interchange];
    world.resource_mut::<Network>().lines[1].stops = vec![interchange, destination];
    world
        .get_mut::<StationQueue>(origin)
        .unwrap()
        .passengers
        .extend([Passenger::new(Shape::Square); 8]);
    world.resource_mut::<PassengerStats>().generated = 8;
    let mut trains = world.query::<&Onboard>();
    let mut queues = world.query::<&StationQueue>();
    let mut saw_full_train = false;
    for _ in 0..3600 {
        app.update();
        let world = app.world();
        let riding: usize = trains.iter(world).map(|train| train.passengers.len()).sum();
        let waiting: usize = queues.iter(world).map(|queue| queue.passengers.len()).sum();
        let delivered = world.resource::<PassengerStats>().delivered;
        assert_eq!(riding as u64 + waiting as u64 + delivered, 8);
        saw_full_train |= world.get::<StationQueue>(origin).unwrap().passengers.len() == 2
            && trains.iter(world).any(|train| train.passengers.len() == 6);
        if delivered == 8 {
            break;
        }
    }
    assert!(saw_full_train);
    let stats = app.world().resource::<PassengerStats>();
    assert_eq!(stats.delivered, 8);
    assert_eq!(stats.delivered_transfers, 8);
    assert!(app.world().resource::<SessionStatus>().started);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Playing
    );
}

#[test]
fn mixed_actions_preserve_order_and_only_restart_once_per_batch() {
    for start_first in [false, true] {
        let mut app = fixture();
        let actions = if start_first {
            [
                SessionAction::NewGame,
                SessionAction::NextMap,
                SessionAction::NextMode,
                SessionAction::NewGame,
            ]
        } else {
            [
                SessionAction::NextMap,
                SessionAction::NextMode,
                SessionAction::NewGame,
                SessionAction::NewGame,
            ]
        };
        for action in actions {
            app.world_mut().write_message(action);
        }
        run(&mut app, 2);
        let maps = app.world().resource::<MapSelection>();
        let modes = app.world().resource::<ModeSelection>();
        // Selection commands after NewGame already belong to Playing and are rejected.
        assert_eq!(maps.selected, maps.active);
        assert_eq!(modes.selected, modes.active);
        assert_eq!(
            maps.active,
            if start_first {
                CityMap::Procedural
            } else {
                CityMap::London
            }
        );
        assert_eq!(
            modes.active,
            if start_first {
                GameMode::Normal
            } else {
                GameMode::Endless
            }
        );
        let world = app.world_mut();
        assert_eq!(world.query::<&Station>().iter(world).count(), 3);
    }
}

#[test]
fn leaving_the_map_releases_held_stock_before_the_next_game_update() {
    let mut app = fixture();
    app.add_plugins(InteractionPlugin);
    app.world_mut().write_message(SessionAction::NewGame);
    run(&mut app, 2);
    app.world_mut().resource_mut::<VehicleDragState>().drag = Some(VehicleDrag {
        source: VehicleSource::StockLocomotive,
        start: Vec2::ZERO,
        position: Vec2::ZERO,
        target: None,
        moved: false,
    });
    app.world_mut()
        .resource_mut::<StockReservations>()
        .locomotives = 1;
    app.world_mut().write_message(SessionAction::Menu);
    app.update();
    assert!(app.world().resource::<VehicleDragState>().drag.is_none());
    assert_eq!(
        *app.world().resource::<StockReservations>(),
        StockReservations::default()
    );
}

fn playing() -> App {
    let mut app = fixture();
    app.world_mut().write_message(SessionAction::NewGame);
    run(&mut app, 2);
    app.world_mut().resource_mut::<PassengerDemand>().enabled = false;
    app
}

#[test]
fn opposite_pause_actions_observe_each_other_without_committing_state_mid_frame() {
    for (initial, actions) in [
        (
            GameState::Playing,
            [SessionAction::Pause, SessionAction::Resume],
        ),
        (
            GameState::Paused,
            [SessionAction::Resume, SessionAction::Pause],
        ),
    ] {
        let mut app = playing();
        app.world_mut()
            .resource_mut::<NextState<GameState>>()
            .set(initial);
        app.update();
        for action in actions {
            app.world_mut().write_message(action);
        }
        app.update();
        assert_eq!(*app.world().resource::<State<GameState>>().get(), initial);
        assert!(
            matches!(app.world().resource::<NextState<GameState>>(), NextState::Pending(state) if *state == initial)
        );
        app.update();
        assert_eq!(*app.world().resource::<State<GameState>>().get(), initial);
    }
}

#[test]
fn a_modal_blocks_later_restart_and_fleet_requests_in_the_same_frame() {
    for (open, expected) in [
        (SessionAction::OpenGuide, GameState::Guide),
        (SessionAction::OpenStatistics, GameState::Statistics),
    ] {
        let mut app = playing();
        let world = app.world_mut();
        world.resource_mut::<GameClock>().elapsed = 20.;
        let stations = world
            .query_filtered::<Entity, With<Station>>()
            .iter(world)
            .collect::<Vec<_>>();
        world.resource_mut::<Network>().lines[0].stops = stations[..2].to_vec();
        world.write_message(open);
        world.write_message(SessionAction::NewGame);
        world.write_message(SessionAction::DeployTrain);
        // Independent adapters must also respect the pending modal.
        world.write_message(mini_metro::game::transfers::VehicleCommand::Deploy(
            mini_metro::game::transfers::RailPlacement {
                line: 0,
                from: stations[0],
                to: stations[1],
                distance: 0.,
            },
        ));
        app.update();
        app.update();
        let world = app.world_mut();
        assert_eq!(*world.resource::<State<GameState>>().get(), expected);
        assert!(world.resource::<GameClock>().elapsed >= 20.);
        assert!(
            stations
                .into_iter()
                .all(|id| world.get::<Station>(id).is_some())
        );
        assert_eq!(
            world
                .query::<&mini_metro::game::simulation::Train>()
                .iter(world)
                .count(),
            1
        );
    }
}

#[test]
fn modals_return_to_the_preceding_actions_state_and_can_close_in_the_same_batch() {
    for (open, close) in [
        (SessionAction::OpenGuide, SessionAction::CloseGuide),
        (
            SessionAction::OpenStatistics,
            SessionAction::CloseStatistics,
        ),
    ] {
        let mut app = playing();
        for action in [SessionAction::Pause, open] {
            app.world_mut().write_message(action);
        }
        run(&mut app, 2);
        app.world_mut().write_message(close);
        run(&mut app, 2);
        assert_eq!(
            *app.world().resource::<State<GameState>>().get(),
            GameState::Paused
        );
        for action in [open, close, SessionAction::Resume] {
            app.world_mut().write_message(action);
        }
        run(&mut app, 2);
        assert_eq!(
            *app.world().resource::<State<GameState>>().get(),
            GameState::Playing
        );
    }
}

#[test]
fn a_pending_weekly_choice_is_applied_once_before_a_following_pause() {
    use mini_metro::game::{
        fleet::Fleet,
        progression::{Upgrade, WeeklyProgress},
    };
    let mut app = playing();
    let carriages = app.world().resource::<Fleet>().carriages;
    app.world_mut().resource_mut::<WeeklyProgress>().offers =
        Some([Upgrade::Carriage, Upgrade::Tunnels]);
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Upgrade);
    for action in [
        SessionAction::ChooseUpgrade(0),
        SessionAction::ChooseUpgrade(0),
        SessionAction::Pause,
    ] {
        app.world_mut().write_message(action);
    }
    run(&mut app, 2);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Paused
    );
    assert_eq!(app.world().resource::<Fleet>().carriages, carriages + 1);
    assert!(app.world().resource::<WeeklyProgress>().offers.is_none());
}

#[test]
fn photo_requests_cannot_override_a_modal_opened_in_the_same_batch() {
    let mut app = playing();
    app.add_plugins((
        InteractionPlugin,
        mini_metro::presentation::photo::PhotoPlugin,
    ));
    app.world_mut().write_message(SessionAction::OpenGuide);
    app.world_mut().write_message(SessionAction::TakePhoto);
    run(&mut app, 2);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Guide
    );
}

#[test]
fn rejected_media_requests_are_not_replayed_after_a_later_state_change() {
    for from_menu in [false, true] {
        let mut app = if from_menu { fixture() } else { playing() };
        app.add_plugins((
            InteractionPlugin,
            mini_metro::presentation::photo::PhotoPlugin,
        ));
        if !from_menu {
            app.world_mut().write_message(SessionAction::OpenGuide);
        }
        app.world_mut().write_message(SessionAction::TakePhoto);
        app.world_mut().write_message(if from_menu {
            SessionAction::NewGame
        } else {
            SessionAction::CloseGuide
        });
        run(&mut app, 2);
        assert_eq!(
            *app.world().resource::<State<GameState>>().get(),
            GameState::Playing
        );
    }
}

#[test]
fn enter_on_the_daily_screen_starts_the_displayed_challenge() {
    use mini_metro::application::session::daily::DailyChallenge;
    use mini_metro::game::records::ScoreScope;
    use mini_metro::presentation::keyboard::KeyboardActionsPlugin;

    for has_session in [false, true] {
        let mut app = fixture();
        app.init_resource::<ButtonInput<KeyCode>>()
            .add_plugins((InteractionPlugin, KeyboardActionsPlugin));
        if has_session {
            for action in [SessionAction::NewGame, SessionAction::Menu] {
                app.world_mut().write_message(action);
                run(&mut app, 2);
            }
        }
        app.world_mut().write_message(SessionAction::ShowDaily);
        run(&mut app, 2);
        let date = app.world().resource::<DailyChallenge>().date;
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Enter);
        run(&mut app, 1);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear();
        run(&mut app, 1);
        assert_eq!(
            *app.world().resource::<State<GameState>>().get(),
            GameState::Playing
        );
        assert_eq!(app.world().resource::<ScoreScope>().daily, Some(date));
        assert_eq!(
            app.world().resource::<MapSelection>().active,
            CityMap::London
        );
    }
}

#[test]
fn menu_shortcuts_act_on_the_visible_screen() {
    use mini_metro::application::session::{MenuFlow, MenuScreen};
    use mini_metro::presentation::keyboard::KeyboardActionsPlugin;
    let mut app = fixture();
    app.init_resource::<ButtonInput<KeyCode>>()
        .add_plugins((InteractionPlugin, KeyboardActionsPlugin));

    let key = |app: &mut App, code| {
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(code);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset(code);
        app.update();
    };
    app.world_mut().write_message(SessionAction::OpenOptions);
    run(&mut app, 2);
    let original = app.world().resource::<MapSelection>().selected;
    key(&mut app, KeyCode::ArrowRight);
    assert_eq!(app.world().resource::<MapSelection>().selected, original);
    key(&mut app, KeyCode::Enter);
    assert_eq!(app.world().resource::<MenuFlow>().screen, MenuScreen::Home);
    assert!(!app.world().resource::<SessionStatus>().started);

    for action in [
        SessionAction::NewGame,
        SessionAction::Menu,
        SessionAction::ShowCities,
        SessionAction::ShowModes,
    ] {
        app.world_mut().write_message(action);
        run(&mut app, 2);
    }
    key(&mut app, KeyCode::Enter);
    assert_eq!(
        app.world().resource::<MenuFlow>().screen,
        MenuScreen::Cities
    );
    key(&mut app, KeyCode::ArrowRight);
    let selected = app.world().resource::<MapSelection>().selected;
    assert_ne!(selected, original);
    key(&mut app, KeyCode::Enter);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Playing
    );
    assert_eq!(app.world().resource::<MapSelection>().active, selected);
}

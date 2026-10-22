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
        passengers::{Passenger, PassengerDemand, PassengerStats, StationQueue},
        state::{GameState, SessionStatus},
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
fn the_complete_simulation_delivers_passengers_without_presentation_or_devices() {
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
    let a = world
        .spawn(Station {
            shape: Shape::Circle,
            position: Vec2::new(-65., 0.),
        })
        .id();
    let b = world
        .spawn(Station {
            shape: Shape::Square,
            position: Vec2::new(65., 0.),
        })
        .id();
    world.resource_mut::<Network>().lines[0].stops = vec![a, b];
    world
        .get_mut::<StationQueue>(a)
        .unwrap()
        .passengers
        .extend([Passenger::new(Shape::Square); 3]);
    world.resource_mut::<PassengerStats>().generated = 3;
    run(&mut app, 240);
    assert!(app.world().resource::<SessionStatus>().started);
    assert_eq!(app.world().resource::<PassengerStats>().delivered, 3);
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
        assert_eq!(maps.selected, CityMap::London);
        assert_eq!(modes.selected, GameMode::Endless);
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

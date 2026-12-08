use bevy::{ecs::message::MessageCursor, prelude::*, time::TimeUpdateStrategy};
use metro_sim::{
    application::session::SessionAction,
    build_seeded_headless_app,
    game::{
        fleet::{Fleet, FleetCommand},
        geometry::TrackPath,
        maps::{CityMap, MapSelection},
        modes::{GameMode, ModeSelection},
        network::Network,
        passengers::{
            Onboard, Passenger, PassengerDemand, PassengerEventKind, PassengerServiceEvent,
            PassengerStats, PassengerStop, StationQueue,
        },
        simulation::{RailLeg, Train},
        snapshot::Snapshot,
        state::{GameState, Overcrowding},
        stations::{Shape, Station},
        terrain::Terrain,
    },
};
use std::time::Duration;

fn fixture(deliveries: usize, boarding: usize) -> (App, [Entity; 2], Entity) {
    let mut app = build_seeded_headless_app(42);
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
        1. / 60.,
    )));
    app.update();
    app.world_mut().resource_mut::<MapSelection>().selected = CityMap::London;
    app.world_mut().resource_mut::<ModeSelection>().selected = GameMode::Creative;
    app.world_mut().write_message(SessionAction::NewGame);
    app.update();
    app.update();
    let world = app.world_mut();
    let old = world
        .query_filtered::<Entity, Or<(With<Station>, With<Train>)>>()
        .iter(world)
        .collect::<Vec<_>>();
    for id in old {
        world.despawn(id);
    }
    world.resource_mut::<PassengerDemand>().enabled = false;
    world.resource_mut::<Terrain>().river = None;
    let ids = [
        (Shape::Circle, Vec2::ZERO),
        (Shape::Square, Vec2::new(260., 0.)),
    ]
    .map(|(shape, position)| world.spawn(Station { shape, position }).id());
    world.resource_mut::<Network>().lines[0].stops = ids.to_vec();
    world
        .get_mut::<StationQueue>(ids[0])
        .unwrap()
        .passengers
        .extend((0..boarding).map(|_| Passenger::new(Shape::Square)));
    world.resource_mut::<PassengerStats>().generated = (deliveries + boarding) as u64;
    let train = world
        .spawn((
            Train {
                track_revision: 0,
                line: 0,
                distance: 0.,
                direction: 1,
                dwell: 0.8,
            },
            RailLeg {
                from: ids[0],
                to: ids[1],
                path: TrackPath::between(Vec2::ZERO, Vec2::new(260., 0.)),
            },
            Onboard {
                passengers: vec![Passenger::new(Shape::Circle); deliveries],
                capacity: 6,
            },
            Transform::default(),
        ))
        .id();
    (app, ids, train)
}

fn conserved(world: &mut World) {
    let waiting: usize = world
        .query::<&StationQueue>()
        .iter(world)
        .map(|q| q.passengers.len())
        .sum();
    let onboard: usize = world
        .query::<&Onboard>()
        .iter(world)
        .map(|q| q.passengers.len())
        .sum();
    let stats = world.resource::<PassengerStats>();
    assert_eq!(
        stats.generated,
        stats.delivered + (waiting + onboard) as u64
    );
}

#[test]
fn london_unloads_then_boards_one_passenger_every_25_ticks() {
    let (mut app, ids, train) = fixture(4, 2);
    app.world_mut().resource_mut::<ModeSelection>().active = GameMode::Normal;
    let mut cursor = MessageCursor::<PassengerServiceEvent>::default();
    let mut events = Vec::new();
    let mut departed = None;
    for tick in 0..240 {
        app.update();
        events.extend(
            cursor
                .read(app.world().resource::<Messages<PassengerServiceEvent>>())
                .copied(),
        );
        conserved(app.world_mut());
        if app.world().get::<Train>(train).unwrap().distance > 0.001 && departed.is_none() {
            departed = Some(tick);
        }
    }
    assert!(events.len() >= 6);
    assert!(
        events[..4]
            .iter()
            .all(|e| e.kind == PassengerEventKind::Delivered && e.station == ids[0])
    );
    assert!(
        events[4..6]
            .iter()
            .all(|e| e.kind == PassengerEventKind::Boarded && e.station == ids[0])
    );
    for pair in events[..6].windows(2) {
        let ticks = (pair[1].at - pair[0].at) * 60.;
        assert!((ticks - 25.).abs() <= 1.001, "{pair:?}");
    }
    assert!(
        departed.unwrap() >= 195,
        "Departure must follow all six operations and release delay"
    );
}

#[test]
fn queue_and_score_stay_unchanged_between_individual_events() {
    let (mut app, ids, train) = fixture(1, 3);
    for _ in 0..20 {
        app.update();
    }
    assert_eq!(app.world().resource::<PassengerStats>().delivered, 0);
    assert_eq!(
        app.world().get::<Onboard>(train).unwrap().passengers.len(),
        1
    );
    assert_eq!(
        app.world()
            .get::<StationQueue>(ids[0])
            .unwrap()
            .passengers
            .len(),
        3
    );
    for _ in 0..10 {
        app.update();
    }
    assert_eq!(app.world().resource::<PassengerStats>().delivered, 1);
    assert!(
        app.world()
            .get::<Onboard>(train)
            .unwrap()
            .passengers
            .is_empty()
    );
    for _ in 0..25 {
        app.update();
    }
    assert_eq!(
        app.world().get::<Onboard>(train).unwrap().passengers.len(),
        1
    );
    assert_eq!(
        app.world()
            .get::<StationQueue>(ids[0])
            .unwrap()
            .passengers
            .len(),
        2
    );
}

#[test]
fn paused_snapshot_in_the_middle_of_three_boardings_resumes_identical_events() {
    let (mut original, _, train) = fixture(0, 3);
    for _ in 0..36 {
        original.update();
    }
    assert_eq!(
        original
            .world()
            .get::<Onboard>(train)
            .unwrap()
            .passengers
            .len(),
        1
    );
    original
        .world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Paused);
    original.update();
    let before = original
        .world()
        .get::<PassengerStop>(train)
        .unwrap()
        .clone();
    for _ in 0..60 {
        original.update();
    }
    assert_eq!(
        &before,
        original.world().get::<PassengerStop>(train).unwrap()
    );
    let snapshot = Snapshot::capture(original.world_mut());
    snapshot.validate().unwrap();
    let snapshot: Snapshot =
        serde_json::from_str(&serde_json::to_string(&snapshot).unwrap()).unwrap();
    let (mut restored, _, _) = fixture(0, 0);
    snapshot.restore(restored.world_mut());
    restored.update();
    original
        .world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Playing);
    restored
        .world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Playing);
    let mut cursors = [
        MessageCursor::<PassengerServiceEvent>::default(),
        MessageCursor::default(),
    ];
    // Discard pre-snapshot messages; only events after resumption are compared.
    cursors[0].clear(
        original
            .world()
            .resource::<Messages<PassengerServiceEvent>>(),
    );
    cursors[1].clear(
        restored
            .world()
            .resource::<Messages<PassengerServiceEvent>>(),
    );
    for _ in 0..160 {
        original.update();
        restored.update();
        let read = |app: &App, cursor: &mut MessageCursor<PassengerServiceEvent>| {
            cursor
                .read(app.world().resource::<Messages<PassengerServiceEvent>>())
                .map(|e| (e.kind, e.passenger.destination, e.at))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            read(&original, &mut cursors[0]),
            read(&restored, &mut cursors[1])
        );
        conserved(original.world_mut());
        conserved(restored.world_mut());
    }
}

#[test]
fn recalling_mid_service_returns_each_owned_passenger_once() {
    let (mut app, ids, train) = fixture(0, 3);
    for _ in 0..30 {
        app.update();
    }
    assert_eq!(
        app.world().get::<Onboard>(train).unwrap().passengers.len(),
        1
    );
    let stock = app.world().resource::<Fleet>().locomotives;
    app.world_mut().write_message(FleetCommand::Recall(0));
    for _ in 0..100 {
        app.update();
        conserved(app.world_mut());
    }
    assert!(app.world().get::<Train>(train).is_none());
    assert_eq!(
        app.world()
            .get::<StationQueue>(ids[0])
            .unwrap()
            .passengers
            .len(),
        3
    );
    assert_eq!(app.world().resource::<Fleet>().locomotives, stock);
}

#[test]
fn snapshots_require_the_current_simulation_rules() {
    let (mut app, _, _) = fixture(2, 3);
    let mut data = serde_json::to_value(Snapshot::capture(app.world_mut())).unwrap();
    for old_rules in [2, 3, 4] {
        data["rules_version"] = old_rules.into();
        assert!(
            serde_json::from_value::<Snapshot>(data.clone())
                .unwrap()
                .validate()
                .is_err()
        );
    }
    data.as_object_mut().unwrap().remove("rules_version");
    assert!(serde_json::from_value::<Snapshot>(data).is_err());
}

#[test]
fn weekly_grace_guarantees_five_remaining_seconds_without_freezing_a_healthy_timer() {
    let (mut app, ids, _) = fixture(0, 0);
    app.world_mut().resource_mut::<ModeSelection>().active = GameMode::Normal;
    app.world_mut()
        .get_mut::<StationQueue>(ids[0])
        .unwrap()
        .passengers = vec![Passenger::new(Shape::Star); 7].into();
    app.world_mut().resource_mut::<PassengerStats>().generated = 7;
    app.world_mut()
        .get_mut::<Overcrowding>(ids[0])
        .unwrap()
        .seconds = 44.;
    app.world_mut()
        .resource_mut::<metro_sim::game::progression::WeeklyProgress>()
        .grace_remaining = 5.;
    for _ in 0..180 {
        app.update();
    }
    assert!((app.world().get::<Overcrowding>(ids[0]).unwrap().seconds - 47.).abs() < 0.001);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Playing
    );
    for _ in 0..125 {
        app.update();
    }
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::GameOver
    );
}

#[test]
fn a_full_unhelpful_train_does_not_suspend_overcrowding() {
    let (mut app, ids, train) = fixture(0, 0);
    app.world_mut().resource_mut::<ModeSelection>().active = GameMode::Normal;
    app.world_mut()
        .get_mut::<Onboard>(train)
        .unwrap()
        .passengers = vec![Passenger::new(Shape::Square); 6];
    app.world_mut()
        .get_mut::<StationQueue>(ids[0])
        .unwrap()
        .passengers = vec![Passenger::new(Shape::Star); 7].into();
    app.world_mut().resource_mut::<PassengerStats>().generated = 13;
    app.world_mut()
        .get_mut::<Overcrowding>(ids[0])
        .unwrap()
        .seconds = 46.8;
    for _ in 0..30 {
        app.update();
    }
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::GameOver
    );
    conserved(app.world_mut());
}

#[test]
fn a_corrupt_withdrawal_cannot_reserve_passengers_the_train_does_not_own() {
    let (mut app, _, _) = fixture(2, 0);
    let mut value = serde_json::to_value(Snapshot::capture(app.world_mut())).unwrap();
    let passenger = value["trains"][0]["onboard"]["passengers"][0].clone();
    value["trains"][0]["service"]["withdrawal"] = serde_json::json!({
        "carriage":null,"passengers":[passenger.clone(),passenger.clone(),passenger]
    });
    let snapshot: Snapshot = serde_json::from_value(value).unwrap();
    assert!(snapshot.validate().is_err());
}

#[test]
fn carriage_service_is_sequential_in_normal_and_parallel_only_in_endless_and_creative() {
    for mode in [
        GameMode::Normal,
        GameMode::Extreme,
        GameMode::Endless,
        GameMode::Creative,
    ] {
        let (mut app, _, train) = fixture(0, 0);
        app.world_mut().resource_mut::<ModeSelection>().active = mode;
        app.world_mut().resource_mut::<Fleet>().locomotives = 3;
        app.world_mut().resource_mut::<Fleet>().carriages = 1;
        app.world_mut()
            .resource_mut::<metro_sim::game::modes::Efficiency>()
            .rewards = 1000;
        app.world_mut()
            .get_mut::<metro_sim::game::fleet::RollingStock>(train)
            .unwrap()
            .carriages = 1;
        let mut onboard = app.world_mut().get_mut::<Onboard>(train).unwrap();
        onboard.capacity = 12;
        onboard.passengers = vec![Passenger::new(Shape::Circle); 12];
        app.world_mut().resource_mut::<PassengerStats>().generated = 12;
        let mut cursor = MessageCursor::<PassengerServiceEvent>::default();
        let mut events = Vec::new();
        for _ in 0..400 {
            app.update();
            events.extend(
                cursor
                    .read(app.world().resource::<Messages<PassengerServiceEvent>>())
                    .filter(|e| e.kind == PassengerEventKind::Delivered)
                    .copied(),
            );
            conserved(app.world_mut());
            if events.len() == 12 {
                break;
            }
        }
        assert_eq!(events.len(), 12, "{mode:?}");
        let parallel = matches!(mode, GameMode::Endless | GameMode::Creative);
        if parallel {
            for pair in events.chunks_exact(2) {
                assert!((pair[0].at - pair[1].at).abs() < 1e-5);
                assert_ne!(pair[0].passenger.unit, pair[1].passenger.unit);
            }
        }
        let expected = if parallel { 5. * 0.4167 } else { 11. * 0.4167 };
        assert!((events.last().unwrap().at - events[0].at - expected).abs() < 1. / 60.);
        Snapshot::capture(app.world_mut()).validate().unwrap();
    }
}

#[test]
fn snapshot_preserves_withdrawn_track_even_if_the_same_stations_are_reconnected() {
    let (mut original, [a, b], old) = fixture(0, 3);
    for _ in 0..8 {
        original.update();
    }
    assert!(
        original
            .world()
            .get::<PassengerStop>(old)
            .unwrap()
            .pending
            .is_some()
    );
    let world = original.world_mut();
    let c = world
        .spawn(Station {
            shape: Shape::Triangle,
            position: Vec2::new(75., 130.),
        })
        .id();
    let mut network = world.resource_mut::<Network>();
    for stops in [vec![a, c, b], vec![a, b]] {
        assert!(network.replace_line(
            0,
            metro_sim::game::network::Line {
                stops,
                closed: false
            },
            GameMode::Creative
        ));
    }
    let snap = Snapshot::capture(world);
    let snap: Snapshot = serde_json::from_slice(&serde_json::to_vec(&snap).unwrap()).unwrap();
    snap.validate().unwrap();
    let (mut restored, _, _) = fixture(0, 0);
    snap.restore(restored.world_mut());
    for app in [&mut original, &mut restored] {
        let world = app.world_mut();
        let mut vehicles = world.query::<(&Train, &RailLeg)>();
        let (train, leg) = vehicles.single(world).unwrap();
        assert!(!train.serves_leg(world.resource::<Network>(), leg));
        let mut cursor = MessageCursor::<PassengerServiceEvent>::default();
        cursor.clear(world.resource::<Messages<PassengerServiceEvent>>());
        for _ in 0..90 {
            app.update();
            assert!(
                cursor
                    .read(app.world().resource::<Messages<PassengerServiceEvent>>())
                    .all(|e| e.kind != PassengerEventKind::Boarded)
            );
            conserved(app.world_mut());
        }
    }
}

#[test]
fn london_placed_stock_cannot_board_at_the_far_platform_during_its_origin_cycle() {
    use metro_sim::game::{
        commands::{ActionPlan, GameCommand, apply_plan, object_id, sync_object_ids},
        motion::TrainMotion,
        state::GameClock,
        transfers::{RailPlacement, VehicleCommand},
    };
    for desktop_command in [false, true] {
        for order in [3u64, 23] {
            let (mut app, [from, to], old) = fixture(0, 0);
            let world = app.world_mut();
            world.despawn(old);
            world.resource_mut::<ModeSelection>().active = GameMode::Normal;
            world.resource_mut::<GameClock>().elapsed = order as f64 / 60.;
            world
                .get_mut::<StationQueue>(to)
                .unwrap()
                .passengers
                .push_back(Passenger::new(Shape::Circle));
            world.resource_mut::<PassengerStats>().generated = 1;
            sync_object_ids(world);
            if desktop_command {
                let path = metro_sim::game::tracks::path_for(
                    world.resource::<Network>(),
                    0,
                    from,
                    to,
                    |id| world.get::<Station>(id).map(|s| s.position),
                )
                .unwrap();
                world.write_message(VehicleCommand::Deploy(RailPlacement {
                    line: 0,
                    from,
                    to,
                    distance: path.length(),
                }));
                world.run_schedule(Update);
            } else {
                let from = object_id(world, from).unwrap();
                let to = object_id(world, to).unwrap();
                assert!(
                    apply_plan(
                        world,
                        &ActionPlan {
                            actions: vec![GameCommand::DeployTrainAt {
                                line: 0,
                                from,
                                to,
                                fraction: 1.
                            }]
                        }
                    )
                    .accepted
                );
            }
            let train = world
                .query_filtered::<Entity, With<Train>>()
                .single(world)
                .unwrap();
            assert!(
                world
                    .get::<TrainMotion>(train)
                    .unwrap()
                    .placement_departure_pending
            );
            assert!(
                (world.get::<Train>(train).unwrap().dwell - (25 - order) as f32 / 60.).abs() < 1e-6
            );
            for _ in order..25 {
                app.update();
                let w = app.world();
                assert!(w.get::<Onboard>(train).unwrap().passengers.is_empty());
                assert_eq!(w.get::<RailLeg>(train).unwrap().from, from);
            }
            for _ in 0..90 {
                app.update();
                if !app
                    .world()
                    .get::<Onboard>(train)
                    .unwrap()
                    .passengers
                    .is_empty()
                {
                    break;
                }
            }
            assert_eq!(
                app.world().get::<Onboard>(train).unwrap().passengers.len(),
                1
            );
            conserved(app.world_mut());
        }
    }
}

#[test]
fn london_mid_placement_checkpoint_replays_the_same_departure() {
    use metro_sim::application::agent::Simulator;
    use metro_sim::game::commands::{ActionPlan, GameCommand};
    let mut game = Simulator::new(42);
    let initial = game.advance_ticks(3).observation;
    let from = initial.stations[0].id;
    let to = initial.stations[1].id;
    let p = ActionPlan {
        actions: vec![
            GameCommand::SetLine {
                line: 0,
                stops: vec![from, to],
                closed: false,
            },
            GameCommand::DeployTrainAt {
                line: 0,
                from,
                to,
                fraction: 1.,
            },
        ],
    };
    assert!(game.apply_plan(&p).accepted);
    game.advance_ticks(4);
    let checkpoint = game.exact_checkpoint();
    let follow = |g: &mut Simulator| {
        (0..70)
            .map(|_| g.advance_ticks(1).observation)
            .collect::<Vec<_>>()
    };
    let first = follow(&mut game);
    game.restore(&checkpoint);
    assert_eq!(follow(&mut game), first);
    assert!(
        first
            .windows(2)
            .any(|p| p[0].trains[0].x != p[1].trains[0].x || p[0].trains[0].y != p[1].trains[0].y)
    );
}

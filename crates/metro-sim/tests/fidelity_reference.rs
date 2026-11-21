//! External-reference timing plus conservation/resume of real fixed simulation.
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
            PassengerStats, PassengerStop, ServicePhase, StationQueue,
        },
        simulation::{RailLeg, Train},
        snapshot::Snapshot,
        state::{DAY_SECONDS, GameClock, GameState, Overcrowding},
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
fn london_score_and_queue_events_follow_the_measured_25_frame_sequence() {
    let (mut app, ids, train) = fixture(4, 2);
    app.world_mut().resource_mut::<ModeSelection>().active = GameMode::Normal;
    let mut cursor = MessageCursor::<PassengerServiceEvent>::default();
    let mut events = Vec::new();
    let mut departed = None;
    let mut frames = String::from("tick,elapsed,score,queue,onboard,distance,speed,dwell,phase\n");
    for tick in 0..240 {
        app.update();
        events.extend(
            cursor
                .read(app.world().resource::<Messages<PassengerServiceEvent>>())
                .copied(),
        );
        conserved(app.world_mut());
        let world = app.world();
        let vehicle = world.get::<Train>(train).unwrap();
        frames.push_str(&format!(
            "{tick},{:.9},{},{},{},{:.9},{:.9},{:.9},{:?}\n",
            world.resource::<GameClock>().elapsed,
            world.resource::<PassengerStats>().delivered,
            world.get::<StationQueue>(ids[0]).unwrap().passengers.len(),
            world.get::<Onboard>(train).unwrap().passengers.len(),
            vehicle.distance,
            world
                .get::<metro_sim::game::motion::TrainMotion>(train)
                .unwrap()
                .speed,
            vehicle.dwell,
            world.get::<PassengerStop>(train).unwrap().phase
        ));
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
    // Independent reference is the frame measurements of original London, not
    // the simulation constant. Quantization may move an event by one frame.
    let measured: serde_json::Value = serde_json::from_str(include_str!(
        "../../../artifacts/fidelity-audit-2026-11-14/measurements/london-score-events.json"
    ))
    .unwrap();
    let reference_delta =
        measured[1]["tfirst"].as_f64().unwrap() - measured[0]["tfirst"].as_f64().unwrap();
    for pair in events[..6].windows(2) {
        assert!(
            (pair[1].at - pair[0].at - reference_delta).abs() < 1. / 60. + 0.0001,
            "{pair:?}"
        );
    }
    if let Some(directory) = std::env::var_os("MINIMETRO_FIDELITY_TRACE_DIR") {
        let path = std::path::PathBuf::from(directory);
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join("london-service-frames.csv"), &frames).unwrap();
        let rows=events.iter().map(|e|serde_json::json!({"at":e.at,"kind":format!("{:?}",e.kind),"unit":e.passenger.unit})).collect::<Vec<_>>();
        std::fs::write(
            path.join("london-service-events.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "rules_version":metro_sim::game::RULES_VERSION,"seed":42,"mode":"Normal","dt":1./60.,
                "original_reference":"measurements/london-score-events.json",
                "reference_delta":reference_delta,"departure_tick":departed,"events":rows
            }))
            .unwrap(),
        )
        .unwrap();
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
fn old_rules_migrate_calendar_progress_without_changing_passengers_or_pressure() {
    let (mut app, ids, _) = fixture(2, 3);
    app.world_mut().resource_mut::<GameClock>().elapsed = 42.;
    app.world_mut()
        .get_mut::<Overcrowding>(ids[0])
        .unwrap()
        .seconds = 31.;
    let mut legacy = serde_json::to_value(Snapshot::capture(app.world_mut())).unwrap();
    legacy.as_object_mut().unwrap().remove("rules_version");
    let mut snapshot: Snapshot = serde_json::from_value(legacy).unwrap();
    assert!(snapshot.migrate_legacy_rules().unwrap());
    assert!(!snapshot.migrate_legacy_rules().unwrap());
    snapshot.restore(app.world_mut());
    assert_eq!(app.world().resource::<GameClock>().elapsed, 70.);
    assert_eq!(app.world().resource::<GameClock>().day(), 4);
    assert_eq!(DAY_SECONDS, 20.);
    assert!(
        app.world_mut()
            .query::<&Overcrowding>()
            .iter(app.world())
            .any(|p| p.seconds == 31.)
    );
    conserved(app.world_mut());
}

#[test]
fn twenty_second_days_keep_two_ten_second_clock_cycles() {
    let mut clock = GameClock { elapsed: 19.999 };
    assert_eq!(clock.day(), 1);
    clock.elapsed = 20.;
    assert_eq!(clock.day(), 2);
    clock.elapsed = 40.;
    assert_eq!(clock.day(), 3);
    assert_eq!(20. / 10., 2.);
    assert_eq!(ServicePhase::Idle, PassengerStop::default().phase);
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

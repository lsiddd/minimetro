//! Integration tests exercise the production fixed schedule, not a parallel model.
use super::*;
use crate::game::{
    network::Line,
    simulation::{STATION_DWELL, SimulationPlugin},
    state::{GameState, GameStatePlugin},
};
use bevy::{state::app::StatesPlugin, time::TimeUpdateStrategy};
use std::time::Duration;

fn fixture() -> (App, [Entity; 3]) {
    let mut app = App::new();
    app.add_plugins((
        crate::test_support::minimal_plugins(),
        StatesPlugin,
        GameStatePlugin,
        SimulationPlugin,
        PassengersPlugin,
    ))
    .init_resource::<Network>()
    .insert_state(GameState::Playing)
    .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
        1.0 / 60.0,
    )));
    app.world_mut().resource_mut::<PassengerDemand>().enabled = false;
    let ids = [
        (Shape::Circle, Vec2::new(-65.0, 0.0)),
        (Shape::Triangle, Vec2::ZERO),
        (Shape::Square, Vec2::new(65.0, 0.0)),
    ]
    .map(|(shape, position)| app.world_mut().spawn(Station { shape, position }).id());
    (app, ids)
}

#[test]
fn saved_demand_rejects_phases_that_could_generate_unbounded_births() {
    let station = Entity::from_bits(1);
    for phase in [1., 1000., f32::MAX] {
        let mut demand = PassengerDemand::seeded(42);
        demand.clocks.insert((station, Shape::Square), phase);
        let text = ron::to_string(&demand).unwrap();
        assert!(
            ron::from_str::<PassengerDemand>(&text).is_err(),
            "Accepted invalid demand phase {phase}"
        );
    }
}
fn run(app: &mut App, frames: usize) {
    for _ in 0..frames {
        app.update();
    }
}
fn enqueue(app: &mut App, station: Entity, destinations: &[Shape]) {
    app.world_mut()
        .get_mut::<StationQueue>(station)
        .unwrap()
        .passengers
        .extend(
            destinations
                .iter()
                .map(|destination| Passenger::new(*destination)),
        );
    app.world_mut().resource_mut::<PassengerStats>().generated += destinations.len() as u64;
}
fn assert_conserved(app: &mut App) {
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
    let stats = world.resource::<PassengerStats>();
    assert_eq!(stats.generated, stats.delivered + (waiting + riding) as u64);
    assert!(
        world
            .query::<&Onboard>()
            .iter(world)
            .all(|q| q.passengers.len() <= q.capacity)
    );
}

fn direct_service_fixture(destinations: &[Shape]) -> (App, Entity, Entity) {
    use crate::game::{
        maps::{CityMap, GrowthProfile, MapSelection},
        progression::WeeklyProgress,
        stations::CityGenerator,
    };
    let (mut app, ids) = fixture();
    app.init_resource::<WeeklyProgress>()
        .insert_resource(MapSelection {
            selected: CityMap::London,
            active: CityMap::London,
        })
        .init_resource::<CityGenerator>();
    app.world_mut()
        .resource_mut::<CityGenerator>()
        .growth
        .tick_for_city(1., GrowthProfile::London);
    app.world_mut().resource_mut::<PassengerDemand>().enabled = true;
    app.world_mut().resource_mut::<Network>().lines[0].stops = ids[..2].to_vec();
    enqueue(&mut app, ids[0], destinations);
    run(&mut app, 2);
    let world = app.world_mut();
    let train = world
        .query_filtered::<Entity, With<Train>>()
        .single(world)
        .unwrap();
    (app, train, ids[0])
}

#[test]
fn overcrowded_boarding_keeps_the_pressure_clock_frozen() {
    use crate::game::{simulation::Transit, state::Overcrowding};

    let (mut app, id, origin) = direct_service_fixture(&[Shape::Triangle; STATION_CAPACITY + 1]);
    let world = app.world_mut();
    assert!(world.get::<PassengerStop>(id).unwrap().relieving_queue());
    world.get_mut::<Overcrowding>(origin).unwrap().seconds = 12.;
    let mut transit = Transit::new(world);
    assert_eq!(transit.run(world, 10, None), 0);
    world.run_schedule(FixedUpdate);
    assert_eq!(world.get::<Overcrowding>(origin).unwrap().seconds, 12.);
}

#[test]
fn unreachable_queue_keeps_the_same_departure_and_boarding_timers() {
    use crate::game::simulation::Transit;
    for destinations in [&[Shape::Square][..], &[Shape::Square, Shape::Triangle]] {
        let (mut fast, id, origin) = direct_service_fixture(destinations);
        let (mut reference, ..) = direct_service_fixture(destinations);
        let mut transit = Transit::new(fast.world_mut());
        let elapsed = transit.run(fast.world_mut(), 100, None);
        assert!(elapsed > 1);
        for _ in 0..elapsed {
            reference.world_mut().run_schedule(FixedUpdate);
        }
        for _ in 0..2 {
            fast.world_mut().run_schedule(FixedUpdate);
            reference.world_mut().run_schedule(FixedUpdate);
            assert_eq!(
                fast.world().get::<PassengerStop>(id),
                reference.world().get::<PassengerStop>(id)
            );
            assert_eq!(
                fast.world().get::<StationQueue>(origin),
                reference.world().get::<StationQueue>(origin)
            );
            assert_eq!(
                fast.world().get::<Train>(id).unwrap().dwell,
                reference.world().get::<Train>(id).unwrap().dwell
            );
        }
    }
}

#[test]
fn direct_boarding_and_unloading_timers_match_every_fixed_tick() {
    use crate::game::simulation::Transit;

    let (mut fast, id, origin) = direct_service_fixture(&[Shape::Triangle; 3]);
    let (mut reference, ..) = direct_service_fixture(&[Shape::Triangle; 3]);
    let mut transit = Transit::new(fast.world_mut());
    for phase in [ServicePhase::Boarding, ServicePhase::Unloading] {
        for _ in 0..600 {
            if fast.world().get::<PassengerStop>(id).unwrap().phase == phase {
                break;
            }
            fast.world_mut().run_schedule(FixedUpdate);
            reference.world_mut().run_schedule(FixedUpdate);
        }
        assert_eq!(fast.world().get::<PassengerStop>(id).unwrap().phase, phase);
        let elapsed = transit.run(fast.world_mut(), 100, None);
        assert!(elapsed > 1);
        for _ in 0..elapsed {
            reference.world_mut().run_schedule(FixedUpdate);
        }
        for _ in 0..2 {
            assert_eq!(
                fast.world().get::<PassengerStop>(id),
                reference.world().get::<PassengerStop>(id)
            );
            assert_eq!(
                fast.world().get::<Train>(id).unwrap().dwell.to_bits(),
                reference.world().get::<Train>(id).unwrap().dwell.to_bits()
            );
            assert_eq!(
                fast.world().get::<StationQueue>(origin),
                reference.world().get::<StationQueue>(origin)
            );
            assert_eq!(
                fast.world().get::<Onboard>(id).unwrap().passengers,
                reference.world().get::<Onboard>(id).unwrap().passengers
            );
            fast.world_mut().run_schedule(FixedUpdate);
            reference.world_mut().run_schedule(FixedUpdate);
        }
    }
}

#[test]
fn reshaped_platform_delivers_waiting_destinations_once_when_serviced() {
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<Network>().lines[0].stops = ids.to_vec();
    enqueue(&mut app, ids[0], &[Shape::Star, Shape::Square, Shape::Star]);
    run(&mut app, 2);
    app.world_mut().get_mut::<Station>(ids[0]).unwrap().shape = Shape::Star;
    run(&mut app, 80);
    assert_eq!(app.world().resource::<PassengerStats>().delivered, 2);
    assert!(
        app.world()
            .get::<StationQueue>(ids[0])
            .unwrap()
            .passengers
            .is_empty()
    );
    assert_conserved(&mut app);
    run(&mut app, 1000);
    assert_eq!(app.world().resource::<PassengerStats>().delivered, 3);
    assert_conserved(&mut app);
}

#[test]
fn boards_with_fifo_capacity_and_delivers_only_matching_shapes() {
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<Network>().lines[0].stops = ids.to_vec();
    enqueue(&mut app, ids[0], &[Shape::Square; 8]);
    run(&mut app, 160);
    let world = app.world_mut();
    assert_eq!(
        world
            .query::<&Onboard>()
            .single(world)
            .unwrap()
            .passengers
            .len(),
        6
    );
    assert_eq!(
        world.get::<StationQueue>(ids[0]).unwrap().passengers.len(),
        2
    );
    run(&mut app, 100);
    assert_eq!(
        app.world().resource::<PassengerStats>().delivered,
        0,
        "Triangle station cannot deliver square passengers"
    );
    run(&mut app, 400);
    assert_eq!(app.world().resource::<PassengerStats>().delivered, 6);
    assert_conserved(&mut app);
}
#[test]
fn transfers_between_lines_and_conserves_every_passenger() {
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<Network>().lines[0].stops = vec![ids[0], ids[1]];
    app.world_mut().resource_mut::<Network>().lines[1].stops = vec![ids[1], ids[2]];
    enqueue(&mut app, ids[0], &[Shape::Square; 3]);
    for _ in 0..1500 {
        app.update();
        assert_conserved(&mut app);
    }
    assert_eq!(app.world().resource::<PassengerStats>().delivered, 3);
}
#[test]
fn disconnected_passengers_wait_until_a_useful_route_exists() {
    let (mut app, ids) = fixture();
    enqueue(&mut app, ids[0], &[Shape::Square]);
    app.world_mut().resource_mut::<Network>().lines[0].stops = vec![ids[0], ids[1]];
    run(&mut app, 200);
    assert_eq!(
        app.world()
            .get::<StationQueue>(ids[0])
            .unwrap()
            .passengers
            .len(),
        1
    );
    app.world_mut().resource_mut::<Network>().lines[0].stops = ids.to_vec();
    run(&mut app, 1200);
    assert_eq!(app.world().resource::<PassengerStats>().delivered, 1);
    assert_conserved(&mut app);
}
#[test]
fn deleting_an_empty_moving_line_preserves_its_occupied_leg_until_arrival() {
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<Network>().lines[0].stops = ids.to_vec();
    let train = (0..120)
        .find_map(|_| {
            app.update();
            let world = app.world_mut();
            let (id, train) = world.query::<(Entity, &Train)>().single(world).ok()?;
            (train.distance > 2.0).then_some(id)
        })
        .expect("Train has departed");
    app.world_mut().resource_mut::<Network>().lines[0] = Line::default();
    run(&mut app, 5);
    let survivor = app
        .world()
        .get::<Train>(train)
        .expect("Train still on track");
    assert!(survivor.distance > 2.0);
    run(&mut app, 400);
    assert!(app.world().get::<Train>(train).is_none());
}

#[test]
fn deleting_an_occupied_line_unloads_at_the_next_station_without_loss() {
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<Network>().lines[0].stops = ids.to_vec();
    enqueue(&mut app, ids[0], &[Shape::Square; 4]);
    run(&mut app, 170);
    app.world_mut().resource_mut::<Network>().lines[0] = default();
    run(&mut app, 5);
    let world = app.world_mut();
    assert_eq!(
        world.query::<&Train>().iter(world).count(),
        1,
        "Occupied train must finish its leg"
    );
    run(&mut app, 400);
    let world = app.world_mut();
    assert_eq!(world.query::<&Train>().iter(world).count(), 0);
    assert_eq!(
        world.get::<StationQueue>(ids[1]).unwrap().passengers.len(),
        4
    );
    assert_conserved(&mut app);
}
#[test]
fn rerouting_while_loaded_does_not_lose_or_misdeliver_passengers() {
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<Network>().lines[0].stops = ids.to_vec();
    enqueue(&mut app, ids[0], &[Shape::Square; 2]);
    run(&mut app, 130);
    app.world_mut().resource_mut::<Network>().lines[0].stops = vec![ids[0], ids[2]];
    for _ in 0..500 {
        app.update();
        assert_conserved(&mut app);
    }
    // The interrupted trip may wait at the disconnected triangle until service returns.
    app.world_mut().resource_mut::<Network>().lines[0].stops = ids.to_vec();
    run(&mut app, 1200);
    assert_eq!(app.world().resource::<PassengerStats>().delivered, 2);
}
#[test]
fn seeded_demand_generates_valid_destinations_and_freezes_while_paused() {
    let (mut app, ids) = fixture();
    *app.world_mut().resource_mut::<PassengerDemand>() = PassengerDemand::seeded(42);
    // Individual station clocks include an initial half-cycle grace period.
    run(&mut app, 2400);
    assert!(app.world().resource::<PassengerStats>().generated >= 7);
    for id in ids {
        let station = app.world().get::<Station>(id).unwrap();
        let queue = app.world().get::<StationQueue>(id).unwrap();
        assert!(
            queue
                .passengers
                .iter()
                .all(|p| demand_profile::allows(station.shape, p.destination))
        );
    }
    let before = app.world().resource::<PassengerStats>().generated;
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Paused);
    run(&mut app, 600);
    assert_eq!(app.world().resource::<PassengerStats>().generated, before);
    assert_conserved(&mut app);
}
#[test]
fn station_capacity_marks_overcrowding_without_discarding_excess_passengers() {
    let mut queue = StationQueue::default();
    queue
        .passengers
        .extend([Passenger::new(Shape::Circle); STATION_CAPACITY]);
    assert!(!queue.overcrowded());
    queue.passengers.push_back(Passenger::new(Shape::Triangle));
    assert!(queue.overcrowded());
    assert_eq!(queue.passengers.len(), STATION_CAPACITY + 1);
}
#[test]
fn closed_line_routes_passengers_in_the_actual_direction() {
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<Network>().lines[0] = Line {
        stops: ids.to_vec(),
        closed: true,
    };
    enqueue(&mut app, ids[2], &[Shape::Circle; 2]);
    run(&mut app, 700);
    assert_eq!(app.world().resource::<PassengerStats>().delivered, 2);
    assert_conserved(&mut app);
}

#[test]
fn eligible_passengers_board_in_queue_order() {
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<Network>().lines[0].stops = ids.to_vec();
    let destinations = [
        Shape::Triangle,
        Shape::Square,
        Shape::Triangle,
        Shape::Square,
        Shape::Triangle,
        Shape::Square,
        Shape::Square,
        Shape::Triangle,
    ];
    enqueue(&mut app, ids[0], &destinations);
    run(&mut app, 160);
    let world = app.world_mut();
    let aboard: Vec<_> = world
        .query::<&Onboard>()
        .single(world)
        .unwrap()
        .passengers
        .iter()
        .map(|p| p.destination)
        .collect();
    assert_eq!(aboard, destinations[..6]);
    let waiting: Vec<_> = world
        .get::<StationQueue>(ids[0])
        .unwrap()
        .passengers
        .iter()
        .map(|p| p.destination)
        .collect();
    assert_eq!(waiting, destinations[6..]);
    assert_conserved(&mut app);
}

#[test]
fn removed_station_unloads_riders_before_vehicle_redeployment_without_inventing_rails() {
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<Network>().lines[0].stops = ids.to_vec();
    enqueue(&mut app, ids[0], &[Shape::Square; 2]);
    run(&mut app, 130);
    app.world_mut().resource_mut::<Network>().lines[0].stops = vec![ids[0], ids[2]];
    run(&mut app, 400);
    assert_eq!(
        app.world()
            .get::<StationQueue>(ids[1])
            .unwrap()
            .passengers
            .len(),
        2
    );
    let world = app.world_mut();
    let mut trains = world.query::<&crate::game::simulation::RailLeg>();
    for leg in trains.iter(world) {
        assert!(
            leg.from != ids[1] && leg.to != ids[1],
            "Redeployment must use committed rails, not an unbudgeted connecting track"
        );
    }
    assert_conserved(&mut app);
}

#[test]
fn every_special_destination_is_delivered_via_a_transfer_without_loss() {
    for shape in Shape::SPECIAL {
        let (mut app, ids) = fixture();
        app.world_mut().get_mut::<Station>(ids[2]).unwrap().shape = shape;
        app.world_mut().resource_mut::<Network>().lines[0].stops = vec![ids[0], ids[1]];
        app.world_mut().resource_mut::<Network>().lines[1].stops = vec![ids[1], ids[2]];
        enqueue(&mut app, ids[0], &[shape; 3]);
        run(&mut app, 1500);
        assert_eq!(
            app.world().resource::<PassengerStats>().delivered,
            3,
            "Special destination {shape:?} was not served"
        );
        assert_conserved(&mut app);
    }
}
#[test]
fn procedural_demand_includes_special_shapes_that_exist_on_the_map() {
    let (mut app, ids) = fixture();
    app.world_mut().get_mut::<Station>(ids[2]).unwrap().shape = Shape::Gem;
    // Isolate a circle origin: triangles cannot generate gem passengers.
    for id in [ids[1], ids[2]] {
        app.world_mut()
            .entity_mut(id)
            .insert(crate::game::creative::StationDemand::Quiet);
    }
    *app.world_mut().resource_mut::<PassengerDemand>() = PassengerDemand::seeded(42);
    run(&mut app, 3600);
    let world = app.world_mut();
    let mut queues = world.query::<&StationQueue>();
    assert!(
        queues
            .iter(world)
            .any(|q| q.passengers.iter().any(|p| p.destination == Shape::Gem))
    );
    assert!(queues.iter(world).all(|q| {
        q.passengers
            .iter()
            .all(|p| matches!(p.destination, Shape::Circle | Shape::Triangle | Shape::Gem))
    }));
    assert_conserved(&mut app);
}

#[test]
fn riders_replan_after_a_station_changes_shape_without_being_misdelivered() {
    let (mut app, ids) = fixture();
    let other_circle = app
        .world_mut()
        .spawn(Station {
            shape: Shape::Circle,
            position: Vec2::new(-200.0, 100.0),
        })
        .id();
    app.world_mut().resource_mut::<Network>().lines[0].stops =
        vec![ids[2], ids[1], ids[0], other_circle];
    enqueue(&mut app, ids[2], &[Shape::Circle; 3]);
    run(&mut app, 130);
    let world = app.world_mut();
    assert_eq!(
        world
            .query::<&Onboard>()
            .single(world)
            .unwrap()
            .passengers
            .len(),
        3
    );
    app.world_mut().get_mut::<Station>(ids[0]).unwrap().shape = Shape::Star;
    run(&mut app, 150);
    assert_eq!(
        app.world().resource::<PassengerStats>().delivered,
        0,
        "Circle passengers must not be delivered at the new star station"
    );
    run(&mut app, 500);
    assert_eq!(app.world().resource::<PassengerStats>().delivered, 3);
    assert_conserved(&mut app);
}

#[test]
fn inserting_a_stop_keeps_the_loaded_leg_then_serves_the_new_destination() {
    use crate::game::modes::GameMode;
    use crate::game::network::Draft;
    use crate::game::simulation::RailLeg;
    use crate::game::simulation::Train;
    let (mut app, ids) = fixture();
    app.world_mut().get_mut::<Station>(ids[1]).unwrap().position = Vec2::new(0., 85.);
    app.world_mut().resource_mut::<Network>().lines[0].stops = vec![ids[0], ids[2]];
    enqueue(&mut app, ids[0], &[Shape::Square; 6]);
    enqueue(&mut app, ids[0], &[Shape::Triangle; 2]);
    run(&mut app, 215);
    let world = app.world_mut();
    let entity = world
        .query_filtered::<Entity, With<Train>>()
        .single(world)
        .unwrap();
    assert_eq!(world.get::<Onboard>(entity).unwrap().passengers.len(), 6);
    let length = world.get::<RailLeg>(entity).unwrap().path.length();
    let old_distance = world.get::<Train>(entity).unwrap().distance;
    let mut network = world.resource_mut::<Network>();
    let mut draft = Draft::begin_insert(0, &network.lines[0], 0, GameMode::Normal).unwrap();
    draft.visit(ids[1]);
    draft.commit(&mut network, GameMode::Normal);
    run(&mut app, 10);
    let leg = app.world().get::<RailLeg>(entity).unwrap();
    assert_eq!((leg.from, leg.to), (ids[0], ids[2]));
    assert_eq!(leg.path.length(), length);
    assert!(app.world().get::<Train>(entity).unwrap().distance > old_distance);
    for _ in 0..1200 {
        app.update();
        assert_conserved(&mut app);
    }
    assert_eq!(app.world().resource::<PassengerStats>().delivered, 8);
    assert_eq!(
        app.world().resource::<Network>().lines[0].stops,
        ids.to_vec()
    );
}

#[test]
fn a_departure_ready_train_blocked_at_a_platform_can_still_board() {
    use crate::game::fleet::RollingStock;
    use crate::game::simulation::RailLeg;
    use crate::game::simulation::Train;
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<Network>().lines[0].stops = ids.to_vec();
    run(&mut app, 5);
    let world = app.world_mut();
    let source = world
        .query_filtered::<Entity, With<Train>>()
        .single(world)
        .unwrap();
    world.get_mut::<Train>(source).unwrap().dwell = 0.;
    world.resource_mut::<Fleet>().carriages = 1;
    let path = crate::game::geometry::TrackPath::between(Vec2::ZERO, Vec2::new(65., 0.));
    world.spawn((
        Train {
            track_revision: 0,
            line: 0,
            distance: 0.,
            direction: 1,
            dwell: 5.,
        },
        RailLeg {
            from: ids[1],
            to: ids[2],
            path,
        },
        RollingStock { carriages: 1 },
        Transform::default(),
    ));
    enqueue(&mut app, ids[0], &[Shape::Square]);
    run(&mut app, 30);
    assert_eq!(app.world().get::<Train>(source).unwrap().distance, 0.);
    assert!(app.world().get::<Train>(source).unwrap().dwell > 0.);
    assert_eq!(
        app.world().get::<Onboard>(source).unwrap().passengers.len(),
        1
    );
    assert_conserved(&mut app);
}

#[test]
fn passengers_wait_for_the_imminent_express_instead_of_boarding_the_available_local() {
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<Network>().lines[0].stops = ids.to_vec();
    app.world_mut().resource_mut::<Network>().lines[1].stops = vec![ids[0], ids[2]];
    run(&mut app, 2);
    let world = app.world_mut();
    let entities = world
        .query::<(Entity, &Train)>()
        .iter(world)
        .map(|(entity, train)| (entity, train.line))
        .collect::<Vec<_>>();
    let local = entities.iter().find(|(_, line)| *line == 0).unwrap().0;
    let express = entities.iter().find(|(_, line)| *line == 1).unwrap().0;
    let path =
        crate::game::tracks::path_for(world.resource::<Network>(), 1, ids[2], ids[0], |entity| {
            world.get::<Station>(entity).map(|station| station.position)
        })
        .unwrap();
    // An imminent arrival starts inside its actual braking envelope. Merely
    // placing a stopped train 6.5 units away no longer means a 0.1s arrival.
    let distance = path.length() - crate::game::motion::DECELERATION * 0.1 * 0.1 * 0.5;
    *world.get_mut::<Train>(express).unwrap() = Train {
        track_revision: 0,
        line: 1,
        distance,
        direction: -1,
        dwell: 0.,
    };
    *world.get_mut::<RailLeg>(express).unwrap() = RailLeg {
        from: ids[2],
        to: ids[0],
        path,
    };
    world.get_mut::<TrainMotion>(express).unwrap().speed = crate::game::motion::DECELERATION * 0.1;
    world.get_mut::<TrainMotion>(express).unwrap().stop_at_next = true;
    world.get_mut::<Train>(local).unwrap().dwell = STATION_DWELL;
    enqueue(&mut app, ids[0], &[Shape::Square; 2]);
    run(&mut app, 4);
    assert_eq!(
        app.world()
            .get::<StationQueue>(ids[0])
            .unwrap()
            .passengers
            .len(),
        2
    );
    assert!(
        app.world()
            .get::<Onboard>(local)
            .unwrap()
            .passengers
            .is_empty()
    );
    let mut cursor = bevy::ecs::message::MessageCursor::<PassengerServiceEvent>::default();
    let mut boarded = 0;
    for _ in 0..900 {
        app.update();
        for event in cursor.read(app.world().resource::<Messages<PassengerServiceEvent>>()) {
            if event.kind == PassengerEventKind::Boarded {
                assert_eq!(
                    event.train, express,
                    "The local must not steal an express reservation"
                );
                boarded += 1;
            }
        }
        if boarded == 2 {
            break;
        }
    }
    assert_eq!(boarded, 2);
    run(&mut app, 600);
    assert_eq!(app.world().resource::<PassengerStats>().delivered, 2);
    assert_conserved(&mut app);
}

#[test]
fn a_slower_parallel_train_boards_remaining_fifo_riders_when_the_faster_one_fills() {
    let (mut app, ids) = fixture();
    app.world_mut().get_mut::<Station>(ids[2]).unwrap().position = Vec2::new(200., 150.);
    for line in 0..2 {
        app.world_mut().resource_mut::<Network>().lines[line].stops = vec![ids[0], ids[2]];
    }
    enqueue(&mut app, ids[0], &[Shape::Square; 10]);
    run(&mut app, 160);
    let world = app.world_mut();
    let mut counts = world
        .query::<&Onboard>()
        .iter(world)
        .map(|onboard| onboard.passengers.len())
        .collect::<Vec<_>>();
    counts.sort_unstable();
    assert_eq!(counts.iter().sum::<usize>(), 10);
    assert!(counts.iter().all(|count| (1..=6).contains(count)));
    assert!(
        world
            .get::<StationQueue>(ids[0])
            .unwrap()
            .passengers
            .is_empty()
    );
    run(&mut app, 600);
    assert_eq!(app.world().resource::<PassengerStats>().delivered, 10);
    assert_conserved(&mut app);
}

#[test]
fn passengers_choose_the_detour_over_a_departure_ready_train_blocked_in_a_convoy() {
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<Network>().lines[0].stops = vec![ids[0], ids[1]];
    app.world_mut().resource_mut::<Network>().lines[1].stops = vec![ids[0], ids[2], ids[1]];
    run(&mut app, 2);
    let world = app.world_mut();
    let trains = world
        .query::<(Entity, &Train)>()
        .iter(world)
        .map(|(entity, train)| (entity, train.line))
        .collect::<Vec<_>>();
    let leader = trains.iter().find(|(_, line)| *line == 0).unwrap().0;
    let alternative = trains.iter().find(|(_, line)| *line == 1).unwrap().0;
    world.get_mut::<Train>(leader).unwrap().dwell = 5.;
    *world.get_mut::<PassengerStop>(leader).unwrap() = PassengerStop {
        station: Some(ids[0]),
        phase: ServicePhase::Departing,
        remaining: 5.,
        ..Default::default()
    };
    world.get_mut::<Onboard>(leader).unwrap().passengers = vec![Passenger::new(Shape::Triangle); 6];
    world.resource_mut::<PassengerStats>().generated = 6;
    let path =
        crate::game::tracks::path_for(world.resource::<Network>(), 0, ids[0], ids[1], |entity| {
            world.get::<Station>(entity).map(|station| station.position)
        })
        .unwrap();
    let follower = world
        .spawn((
            Train {
                track_revision: 0,
                line: 0,
                distance: 0.,
                direction: 1,
                dwell: 0.,
            },
            RailLeg {
                from: ids[0],
                to: ids[1],
                path,
            },
            Transform::default(),
        ))
        .id();
    enqueue(&mut app, ids[0], &[Shape::Triangle; 6]);
    run(&mut app, 210);
    assert!(
        app.world()
            .get::<Onboard>(follower)
            .unwrap()
            .passengers
            .is_empty()
    );
    assert_eq!(
        app.world()
            .get::<Onboard>(alternative)
            .unwrap()
            .passengers
            .len(),
        6
    );
    assert_conserved(&mut app);
    run(&mut app, 1200);
    assert_eq!(app.world().resource::<PassengerStats>().delivered, 12);
    assert_conserved(&mut app);
}

#[test]
fn seats_freed_at_the_current_destination_are_visible_to_every_platform_decision() {
    for express_line in [0, 1] {
        let (mut app, [a, b, c]) = fixture();
        app.world_mut().get_mut::<Station>(c).unwrap().position = Vec2::new(0., 40.);
        app.world_mut().resource_mut::<Network>().lines[express_line].stops = vec![a, b];
        app.world_mut().resource_mut::<Network>().lines[1 - express_line].stops = vec![a, c, b];
        run(&mut app, 2);
        let world = app.world_mut();
        let vehicles = world
            .query::<(Entity, &Train)>()
            .iter(world)
            .map(|(e, t)| (e, t.line))
            .collect::<Vec<_>>();
        let express = vehicles.iter().find(|(_, l)| *l == express_line).unwrap().0;
        let local = vehicles.iter().find(|(_, l)| *l != express_line).unwrap().0;
        world.get_mut::<Onboard>(express).unwrap().passengers =
            vec![Passenger::new(Shape::Circle); 6];
        world.resource_mut::<PassengerStats>().generated = 6;
        for (entity, _) in vehicles {
            world.get_mut::<Train>(entity).unwrap().dwell = 0.5;
        }
        enqueue(&mut app, a, &[Shape::Triangle; 6]);
        run(&mut app, 1);
        assert!(
            app.world()
                .get::<Onboard>(local)
                .unwrap()
                .passengers
                .is_empty(),
            "A detour stole riders before the direct train unloaded (line {express_line})"
        );
        assert_eq!(
            app.world()
                .get::<Onboard>(express)
                .unwrap()
                .passengers
                .len(),
            6
        );
        assert_eq!(app.world().resource::<PassengerStats>().delivered, 0);
        assert_conserved(&mut app);
        run(&mut app, 1500);
        assert_eq!(app.world().resource::<PassengerStats>().delivered, 12);
        assert_conserved(&mut app);
    }
}

#[test]
fn an_unchanged_platform_load_does_not_invalidate_the_passenger_renderer() {
    #[derive(Resource, Default)]
    struct Changes(usize);
    fn observe(loads: Query<Ref<Onboard>>, mut changes: ResMut<Changes>) {
        changes.0 += loads.iter().filter(|load| load.is_changed()).count();
    }
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<Network>().lines[0].stops = ids.to_vec();
    enqueue(&mut app, ids[0], &[Shape::Square; 6]);
    run(&mut app, 2);
    let world = app.world_mut();
    let train = world
        .query_filtered::<Entity, With<Train>>()
        .single(world)
        .unwrap();
    world.get_mut::<Onboard>(train).unwrap().passengers = vec![Passenger::new(Shape::Square); 6];
    world
        .get_mut::<StationQueue>(ids[0])
        .unwrap()
        .passengers
        .clear();
    world.get_mut::<Train>(train).unwrap().dwell = 100.;
    *world.get_mut::<PassengerStop>(train).unwrap() = PassengerStop {
        station: Some(ids[0]),
        phase: ServicePhase::Departing,
        remaining: 100.,
        ..Default::default()
    };
    app.init_resource::<Changes>()
        .add_systems(PostUpdate, observe);
    run(&mut app, 2); // Establish the observer's change tick.
    app.world_mut().resource_mut::<Changes>().0 = 0;
    run(&mut app, 120);
    assert_eq!(
        app.world().resource::<Changes>().0,
        0,
        "A stationary, unchanged load should keep its existing glyph entities"
    );
    assert_conserved(&mut app);
    assert_eq!(
        app.world_mut()
            .query::<&Onboard>()
            .single(app.world())
            .unwrap()
            .passengers
            .len(),
        6
    );
}

#[test]
fn triangle_demand_uses_available_profile_destinations_and_waits_if_none_exist() {
    use crate::game::creative::StationDemand;
    let (mut app, ids) = fixture();
    app.world_mut()
        .resource_mut::<crate::game::modes::ModeSelection>()
        .active = crate::game::modes::GameMode::Endless;
    app.world_mut()
        .entity_mut(ids[0])
        .insert(StationDemand::Quiet);
    app.world_mut()
        .entity_mut(ids[2])
        .insert(StationDemand::Quiet);
    let special = [Shape::Star, Shape::Pentagon, Shape::Gem].map(|shape| {
        app.world_mut()
            .spawn((
                Station {
                    shape,
                    position: Vec2::new(200., 200.),
                },
                StationDemand::Quiet,
            ))
            .id()
    });
    *app.world_mut().resource_mut::<PassengerDemand>() = PassengerDemand::seeded(42);
    run(&mut app, 24000);
    let queue = app.world().get::<StationQueue>(ids[1]).unwrap();
    assert!(queue.passengers.len() > 50);
    for shape in [Shape::Circle, Shape::Star, Shape::Pentagon] {
        assert!(queue.passengers.iter().any(|p| p.destination == shape));
    }
    assert!(
        queue
            .passengers
            .iter()
            .all(|p| matches!(p.destination, Shape::Circle | Shape::Star | Shape::Pentagon))
    );
    assert_conserved(&mut app);
    for id in [ids[0], special[0], special[1]] {
        app.world_mut().despawn(id);
    }
    let generated = app.world().resource::<PassengerStats>().generated;
    run(&mut app, 600);
    assert_eq!(
        app.world().resource::<PassengerStats>().generated,
        generated
    );
    assert_conserved(&mut app);
}

#[test]
fn city_growth_adds_demand_without_diluting_existing_station_cadences() {
    let (mut baseline, original) = fixture();
    let (mut expanded, existing) = fixture();
    for app in [&mut baseline, &mut expanded] {
        app.world_mut()
            .resource_mut::<crate::game::modes::ModeSelection>()
            .active = crate::game::modes::GameMode::Endless;
        *app.world_mut().resource_mut::<PassengerDemand>() = PassengerDemand::seeded(42);
        run(app, 2);
    }
    for index in 0..12 {
        expanded.world_mut().spawn(Station {
            shape: Shape::Circle,
            position: Vec2::new(index as f32 * 100., 300.),
        });
    }
    run(&mut baseline, 1800);
    run(&mut expanded, 1800);
    for (a, b) in original.into_iter().zip(existing) {
        assert_eq!(
            baseline
                .world()
                .get::<StationQueue>(a)
                .unwrap()
                .passengers
                .len(),
            expanded
                .world()
                .get::<StationQueue>(b)
                .unwrap()
                .passengers
                .len()
        );
    }
    assert!(
        expanded.world().resource::<PassengerStats>().generated
            > baseline.world().resource::<PassengerStats>().generated * 3
    );
    assert_conserved(&mut baseline);
    assert_conserved(&mut expanded);
}

#[test]
fn cached_demand_matches_a_fresh_topology_across_edits_disabling_and_pause() {
    use crate::game::{
        creative::StationDemand,
        modes::{GameMode, ModeSelection},
    };
    let (mut cached, ids) = fixture();
    let (mut fresh, other_ids) = fixture();
    assert_eq!(ids, other_ids);
    for app in [&mut cached, &mut fresh] {
        app.world_mut().resource_mut::<ModeSelection>().active = GameMode::Endless;
        *app.world_mut().resource_mut::<PassengerDemand>() = PassengerDemand::seeded(42);
    }
    let mut rare = [None; 2];
    for frame in 0..1800 {
        for (index, app) in [&mut cached, &mut fresh].into_iter().enumerate() {
            let world = app.world_mut();
            match frame {
                120 => {
                    world.entity_mut(ids[0]).insert(StationDemand::Quiet);
                }
                240 => {
                    world.entity_mut(ids[0]).remove::<StationDemand>();
                }
                360 => {
                    rare[index] = Some(
                        world
                            .spawn((
                                Station {
                                    shape: Shape::Gem,
                                    position: Vec2::new(200., 200.),
                                },
                                StationDemand::Quiet,
                            ))
                            .id(),
                    );
                }
                480 => {
                    world.resource_mut::<PassengerDemand>().enabled = false;
                    world.entity_mut(ids[1]).insert(StationDemand::Quiet);
                }
                600 => {
                    world.entity_mut(ids[1]).remove::<StationDemand>();
                    world.despawn(rare[index].unwrap());
                }
                720 => {
                    world.resource_mut::<PassengerDemand>().enabled = true;
                }
                840 => {
                    world
                        .resource_mut::<NextState<GameState>>()
                        .set(GameState::Paused);
                }
                900 => {
                    world.entity_mut(ids[0]).insert(StationDemand::Quiet);
                }
                960 => {
                    world.entity_mut(ids[0]).remove::<StationDemand>();
                }
                1080 => {
                    world
                        .resource_mut::<NextState<GameState>>()
                        .set(GameState::Playing);
                }
                1200 => {
                    world.get_mut::<Station>(ids[2]).unwrap().shape = Shape::Star;
                }
                1320 => {
                    world.entity_mut(ids[1]).insert(StationDemand::Busy);
                }
                1440 => {
                    world.entity_mut(ids[1]).remove::<StationDemand>();
                }
                _ => {}
            }
        }
        // Force the reference app to rebuild every tick without changing its model.
        let world = fresh.world_mut();
        for mut station in world.query::<&mut Station>().iter_mut(world) {
            station.set_changed();
        }
        cached.update();
        fresh.update();
        assert_eq!(
            ron::to_string(cached.world().resource::<PassengerDemand>()).unwrap(),
            ron::to_string(fresh.world().resource::<PassengerDemand>()).unwrap(),
            "Demand phase or RNG diverged at frame {frame}",
        );
        for id in ids {
            assert_eq!(
                cached.world().get::<StationQueue>(id),
                fresh.world().get::<StationQueue>(id)
            );
        }
    }
    assert!(cached.world().resource::<PassengerStats>().generated > 0);
    assert_conserved(&mut cached);
    assert_conserved(&mut fresh);
}

#[test]
fn routing_observes_removed_facilities_and_stations_during_pause() {
    use crate::game::interchanges::{INTERCHANGE_DWELL, Interchange};
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<Network>().lines[0].stops = ids.to_vec();
    run(&mut app, 2);
    let initial = app
        .world()
        .resource::<Routing>()
        .cost(ids[0], Shape::Square);
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Paused);
    run(&mut app, 2);
    app.world_mut().entity_mut(ids[0]).insert(Interchange);
    run(&mut app, 2);
    let upgraded = app
        .world()
        .resource::<Routing>()
        .cost(ids[0], Shape::Square);
    assert!((initial - upgraded - (STATION_DWELL - INTERCHANGE_DWELL)).abs() < 0.001);
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(1)));
    app.world_mut().entity_mut(ids[0]).remove::<Interchange>();
    run(&mut app, 3);
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
        20,
    )));
    run(&mut app, 1);
    assert_eq!(
        app.world()
            .resource::<Routing>()
            .cost(ids[0], Shape::Square),
        initial
    );
    app.world_mut().entity_mut(ids[2]).remove::<Station>();
    run(&mut app, 8);
    assert!(
        app.world()
            .resource::<Routing>()
            .cost(ids[0], Shape::Square)
            .is_infinite()
    );
}

#[test]
fn demand_removals_between_fixed_ticks_survive_multiple_render_frames() {
    use crate::game::creative::StationDemand;
    let (mut app, ids) = fixture();
    for id in ids {
        app.world_mut().entity_mut(id).insert(StationDemand::Quiet);
    }
    *app.world_mut().resource_mut::<PassengerDemand>() = PassengerDemand::seeded(42);
    run(&mut app, 2);
    let elapsed = app
        .world()
        .resource::<crate::game::state::GameClock>()
        .elapsed;
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(1)));
    app.world_mut().entity_mut(ids[0]).remove::<StationDemand>();
    run(&mut app, 3);
    assert_eq!(
        app.world()
            .resource::<crate::game::state::GameClock>()
            .elapsed,
        elapsed
    );
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
        100,
    )));
    run(&mut app, 200);
    assert!(
        !app.world()
            .get::<StationQueue>(ids[0])
            .unwrap()
            .passengers
            .is_empty()
    );
    for id in &ids[1..] {
        assert!(
            app.world()
                .get::<StationQueue>(*id)
                .unwrap()
                .passengers
                .is_empty()
        );
    }
    assert_conserved(&mut app);
}

#[test]
fn new_destination_types_add_flow_without_diluting_existing_types_or_multiplying_duplicates() {
    let (mut baseline, ids) = fixture();
    let (mut extended, extra_ids) = fixture();
    let (mut duplicate, duplicate_ids) = fixture();
    for app in [&mut baseline, &mut extended, &mut duplicate] {
        app.world_mut()
            .resource_mut::<crate::game::modes::ModeSelection>()
            .active = crate::game::modes::GameMode::Endless;
        *app.world_mut().resource_mut::<PassengerDemand>() = PassengerDemand::seeded(42);
        run(app, 2);
    }
    for (app, count) in [(&mut extended, 1), (&mut duplicate, 2)] {
        for _ in 0..count {
            app.world_mut().spawn((
                Station {
                    shape: Shape::Gem,
                    position: Vec2::new(200., 200.),
                },
                crate::game::creative::StationDemand::Quiet,
            ));
        }
    }
    for app in [&mut baseline, &mut extended, &mut duplicate] {
        run(app, 3600);
    }
    let count = |app: &App, entity, shape| {
        app.world()
            .get::<StationQueue>(entity)
            .unwrap()
            .passengers
            .iter()
            .filter(|p| p.destination == shape)
            .count()
    };
    for ((a, b), c) in ids.into_iter().zip(extra_ids).zip(duplicate_ids) {
        for shape in Shape::BASIC {
            assert_eq!(count(&baseline, a, shape), count(&extended, b, shape));
            assert_eq!(count(&extended, b, shape), count(&duplicate, c, shape));
        }
        assert_eq!(
            count(&extended, b, Shape::Gem),
            count(&duplicate, c, Shape::Gem)
        );
    }
    assert!(count(&extended, extra_ids[0], Shape::Gem) > 0);
    for app in [&mut baseline, &mut extended, &mut duplicate] {
        assert_conserved(app);
    }
}

#[test]
fn platform_overflow_uses_available_services_with_individual_boarding() {
    for express_line in [0, 1] {
        let (mut app, [a, b, c]) = fixture();
        app.world_mut().get_mut::<Station>(c).unwrap().position = Vec2::new(0., 40.);
        app.world_mut().resource_mut::<Network>().lines[express_line].stops = vec![a, b];
        app.world_mut().resource_mut::<Network>().lines[1 - express_line].stops = vec![a, c, b];
        run(&mut app, 2);
        let world = app.world_mut();
        let vehicles = world
            .query::<(Entity, &Train)>()
            .iter(world)
            .map(|(entity, train)| (entity, train.line))
            .collect::<Vec<_>>();
        let express = vehicles
            .iter()
            .find(|(_, line)| *line == express_line)
            .unwrap()
            .0;
        let local = vehicles
            .iter()
            .find(|(_, line)| *line != express_line)
            .unwrap()
            .0;
        for (entity, _) in vehicles {
            world.get_mut::<Train>(entity).unwrap().dwell = 0.5;
        }
        enqueue(&mut app, a, &[Shape::Triangle; 8]);
        run(&mut app, 200);
        let direct = app
            .world()
            .get::<Onboard>(express)
            .unwrap()
            .passengers
            .len();
        let alternate = app.world().get::<Onboard>(local).unwrap().passengers.len();
        assert_eq!(direct + alternate, 8);
        assert!(direct <= 6 && alternate <= 6);
        assert!(
            app.world()
                .get::<StationQueue>(a)
                .unwrap()
                .passengers
                .is_empty()
        );
        assert_conserved(&mut app);
        run(&mut app, 1200);
        assert_eq!(app.world().resource::<PassengerStats>().delivered, 8);
        assert_conserved(&mut app);
    }
}

#[test]
fn completed_trip_distance_counts_movement_and_preserves_distance_across_transfers() {
    let mut waiting = Vec::new();
    for transfer in [false, true] {
        let (mut app, [a, b, c]) = fixture();
        if transfer {
            app.world_mut().resource_mut::<Network>().lines[0].stops = vec![a, b];
            app.world_mut().resource_mut::<Network>().lines[1].stops = vec![b, c];
        } else {
            app.world_mut().resource_mut::<Network>().lines[0].stops = vec![a, c];
        }
        enqueue(&mut app, a, &[Shape::Square; 2]);
        run(&mut app, 1800);
        let stats = app.world().resource::<PassengerStats>();
        assert_eq!(stats.delivered, 2);
        assert!(
            (stats.delivered_distance - 260.).abs() < 0.02,
            "Incorrect distance with transfer={transfer}: {}",
            stats.delivered_distance
        );
        assert!(stats.train_distance > stats.delivered_distance);
        assert_eq!(stats.delivered_transfers, if transfer { 2 } else { 0 });
        assert!(stats.delivered_waiting > 0.);
        waiting.push(stats.delivered_waiting);
        assert_conserved(&mut app);
    }
    assert!(
        waiting[1] > waiting[0] + 1.,
        "Transfer platform waiting time was not retained"
    );
}

#[test]
fn nonvisual_trip_statistics_do_not_invalidate_queue_or_train_glyphs_each_step() {
    #[derive(Resource, Default)]
    struct Changes {
        queues: usize,
        trains: usize,
    }
    fn observe(
        queues: Query<Ref<StationQueue>>,
        trains: Query<Ref<Onboard>>,
        mut changes: ResMut<Changes>,
    ) {
        changes.queues += queues.iter().filter(|queue| queue.is_changed()).count();
        changes.trains += trains.iter().filter(|train| train.is_changed()).count();
    }
    let (mut app, [a, _, c]) = fixture();
    app.world_mut().resource_mut::<Network>().lines[0].stops = vec![a, c];
    enqueue(
        &mut app,
        a,
        &[Shape::Square, Shape::Square, Shape::Triangle],
    );
    run(&mut app, 140);
    app.init_resource::<Changes>()
        .add_systems(PostUpdate, observe);
    run(&mut app, 2);
    *app.world_mut().resource_mut::<Changes>() = Changes::default();
    run(&mut app, 20);
    assert_eq!(app.world().resource::<Changes>().queues, 0);
    assert_eq!(app.world().resource::<Changes>().trains, 0);
    let queue = app.world().get::<StationQueue>(a).unwrap();
    assert!(queue.waiting_time(queue.passengers.front().unwrap()) > 0.);
    let world = app.world_mut();
    assert!(world.query::<&Onboard>().single(world).unwrap().passengers[0].distance > 0.);
    assert_conserved(&mut app);
}

#[test]
fn platform_clock_preserves_eager_waiting_across_arrivals_boarding_and_saves() {
    let mut app = App::new();
    let mut time = Time::<Fixed>::default();
    time.advance_by(std::time::Duration::from_millis(20));
    app.insert_resource(time)
        .add_systems(Update, super::wait_on_platforms);
    let entity = app.world_mut().spawn(StationQueue::default()).id();
    let mut eager = VecDeque::<Passenger>::new();
    for tick in 0..600 {
        if tick % 7 == 0 {
            let mut passenger = Passenger::new(Shape::Circle);
            passenger.waiting = 3.25;
            eager.push_back(passenger);
            app.world_mut()
                .get_mut::<StationQueue>(entity)
                .unwrap()
                .passengers
                .push_back(passenger);
        }
        for p in &mut eager {
            p.waiting += 0.02;
        }
        app.update();
        if tick % 11 == 0 && !eager.is_empty() {
            let mut queue = app.world_mut().get_mut::<StationQueue>(entity).unwrap();
            let actual = queue
                .passengers
                .pop_front()
                .unwrap()
                .settle_waiting(queue.wait_clock);
            let expected = eager.pop_front().unwrap();
            assert!((actual.waiting - expected.waiting).abs() < 1e-10);
            assert_eq!(actual.waiting_since, None);
        }
        if tick % 79 == 0 {
            let queue = app.world().get::<StationQueue>(entity).unwrap();
            let saved = ron::to_string(queue).unwrap();
            let restored: StationQueue = ron::from_str(&saved).unwrap();
            assert_eq!(&restored, queue);
            for (actual, expected) in restored.passengers.iter().zip(&eager) {
                assert!((restored.waiting_time(actual) - expected.waiting).abs() < 1e-10);
            }
            app.world_mut().entity_mut(entity).insert(restored);
        }
    }
}

fn edit_red(app: &mut App, stops: &[Entity]) {
    assert!(app.world_mut().resource_mut::<Network>().replace_line(
        0,
        Line {
            stops: stops.to_vec(),
            closed: false
        },
        crate::game::modes::GameMode::Normal,
    ));
}

fn next_events(
    app: &mut App,
    cursor: &mut bevy::ecs::message::MessageCursor<PassengerServiceEvent>,
) -> Vec<PassengerServiceEvent> {
    app.update();
    cursor
        .read(app.world().resource::<Messages<PassengerServiceEvent>>())
        .copied()
        .collect()
}

#[test]
fn closing_a_line_mid_boarding_cancels_the_queue_and_assigns_spare_stock_to_the_new_colour() {
    let (mut app, [a, b, c]) = fixture();
    let d = app
        .world_mut()
        .spawn(Station {
            shape: Shape::Star,
            position: Vec2::new(130., 80.),
        })
        .id();
    edit_red(&mut app, &[a, b]);
    enqueue(&mut app, a, &[Shape::Triangle; 4]);
    let mut cursor = default();
    let old = (0..100)
        .find_map(|_| {
            next_events(&mut app, &mut cursor)
                .into_iter()
                .find(|e| e.kind == PassengerEventKind::Boarded)
                .map(|e| e.train)
        })
        .unwrap();
    let stop = app.world().get::<PassengerStop>(old).unwrap();
    assert_eq!(stop.pending.unwrap().phase, ServicePhase::Boarding);
    edit_red(&mut app, &[c, d]);

    let mut events = next_events(&mut app, &mut cursor);
    let world = app.world_mut();
    let mut trains = world.query::<(Entity, &Train, &RailLeg)>();
    assert_eq!(
        trains.iter(world).count(),
        2,
        "spare locomotive starts before the old train empties"
    );
    assert!(trains.iter(world).any(|(id, t, leg)| id != old
        && (leg.from, leg.to) == (c, d)
        && t.serves_leg(world.resource::<Network>(), leg)));
    let stop = world.get::<PassengerStop>(old).unwrap();
    assert_eq!(stop.boarding, [0; 10]);
    assert_eq!(stop.pending.unwrap().phase, ServicePhase::Transferring);
    for _ in 0..100 {
        events.extend(next_events(&mut app, &mut cursor));
    }
    assert!(app.world().get::<Train>(old).is_none());
    let old_events: Vec<_> = events
        .iter()
        .filter(|e| e.train == old)
        .map(|e| (e.station, e.kind))
        .collect();
    assert_eq!(old_events, [(a, PassengerEventKind::Transferred)]);
    assert_eq!(
        app.world().get::<StationQueue>(a).unwrap().passengers.len(),
        4
    );
    assert_conserved(&mut app);
}

#[test]
fn a_redrawn_link_with_the_same_stations_cannot_fulfil_an_old_boarding_reservation() {
    let (mut app, [a, b, c]) = fixture();
    edit_red(&mut app, &[a, b]);
    enqueue(&mut app, a, &[Shape::Triangle; 2]);
    enqueue(&mut app, b, &[Shape::Circle]);
    let mut cursor = default();
    let old = (0..20)
        .find_map(|_| {
            next_events(&mut app, &mut cursor);
            let world = app.world_mut();
            world
                .query::<(Entity, &PassengerStop)>()
                .iter(world)
                .find(|(_, stop)| {
                    stop.pending
                        .is_some_and(|p| p.phase == ServicePhase::Boarding)
                })
                .map(|(id, _)| id)
        })
        .unwrap();
    // No intervening simulation tick: topology ends up identical before the reservation is due.
    edit_red(&mut app, &[a, c, b]);
    edit_red(&mut app, &[a, b]);
    let world = app.world();
    assert!(
        world
            .get::<Train>(old)
            .unwrap()
            .route(world.resource::<Network>())
            .is_some()
    );
    assert!(!world.get::<Train>(old).unwrap().serves_leg(
        world.resource::<Network>(),
        world.get::<RailLeg>(old).unwrap()
    ));
    let first = (0..800)
        .find_map(|_| {
            next_events(&mut app, &mut cursor)
                .into_iter()
                .find(|e| e.kind == PassengerEventKind::Boarded)
        })
        .unwrap();
    assert_eq!(
        (first.train, first.station),
        (old, b),
        "old physical link must reach B before this train offers service again"
    );
    assert_eq!(
        app.world().get::<StationQueue>(a).unwrap().passengers.len(),
        2
    );
    for _ in 0..900 {
        next_events(&mut app, &mut cursor);
    }
    assert_eq!(app.world().resource::<PassengerStats>().delivered, 3);
    assert_conserved(&mut app);
}

#[test]
fn a_moving_closed_line_empties_the_next_platform_even_when_its_colour_returns_there() {
    let (mut app, [a, b, c]) = fixture();
    let [d, e] = [Vec2::new(30., 100.), Vec2::new(150., 100.)].map(|position| {
        app.world_mut()
            .spawn(Station {
                shape: Shape::Star,
                position,
            })
            .id()
    });
    app.world_mut()
        .resource_mut::<crate::game::fleet::Fleet>()
        .locomotives = 1;
    edit_red(&mut app, &[a, b, c]);
    enqueue(&mut app, a, &[Shape::Triangle, Shape::Square]);
    let mut cursor = default();
    let old = (0..250)
        .find_map(|_| {
            next_events(&mut app, &mut cursor);
            let world = app.world_mut();
            world
                .query::<(Entity, &Train, &Onboard)>()
                .iter(world)
                .find(|(_, t, o)| t.distance > 1. && o.passengers.len() == 2)
                .map(|(id, _, _)| id)
        })
        .expect("train must be moving with both riders");
    edit_red(&mut app, &[d, e]);
    edit_red(&mut app, &[b, c]);
    let mut unloading = Vec::new();
    for _ in 0..900 {
        for event in next_events(&mut app, &mut cursor) {
            if event.train == old {
                unloading.push((event.station, event.kind, event.passenger.destination));
            }
        }
        assert_conserved(&mut app);
        let world = app.world_mut();
        assert!(
            world.query::<&Train>().iter(world).count() <= 1,
            "old train still consumes the only locomotive"
        );
        if world.get::<Train>(old).is_none() {
            break;
        }
    }
    assert!(app.world().get::<Train>(old).is_none());
    assert_eq!(
        unloading,
        [
            (b, PassengerEventKind::Delivered, Shape::Triangle),
            (b, PassengerEventKind::Transferred, Shape::Square)
        ]
    );
    let pickup = (0..200)
        .find_map(|_| {
            next_events(&mut app, &mut cursor)
                .into_iter()
                .find(|e| e.kind == PassengerEventKind::Boarded)
        })
        .unwrap();
    assert_ne!(pickup.train, old);
    assert_eq!(
        (pickup.station, pickup.passenger.destination),
        (b, Shape::Square)
    );
    assert_conserved(&mut app);
}

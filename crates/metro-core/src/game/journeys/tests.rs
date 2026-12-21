use super::*;
use crate::game::simulation::STATION_DWELL;
use crate::game::simulation::TRAIN_SPEED;
use crate::game::{geometry::TrackPath, network::Line};

#[test]
fn persistent_forecasts_match_fresh_planners_after_live_and_topology_changes() {
    let [a, b, c, d] = ids();
    let mut map = vec![
        (a, Shape::Circle, Vec2::ZERO),
        (b, Shape::Triangle, Vec2::new(0., 200.)),
        (c, Shape::Square, Vec2::new(260., 0.)),
        (d, Shape::Star, Vec2::new(260., 200.)),
    ];
    let mut network = Network::default();
    network.lines[0].stops = vec![a, b, d, c];
    network.lines[1].stops = vec![a, c];
    let mut cache = JourneyCache::default();
    let mut interchanges = HashSet::new();
    for step in 0..12 {
        match step {
            3 => map[1].2.x += 80.,
            4 => map[3].1 = Shape::Pentagon,
            5 => {
                interchanges.insert(b);
            }
            6 => {
                interchanges.clear();
            }
            7 => {
                network.lines[0].stops = vec![a, b, c];
                map.pop();
            }
            8 => network.lines[1].stops.clear(),
            9 => network.lines[0].closed = true,
            _ => {}
        }
        let mut service = sample(&network, &map, 0, a, b, 1);
        service.dwell = step as f32 * 0.3;
        service.full = step % 2 == 0;
        service.unload_destinations[1] = true;
        let queues = [(b, 2), (a, 5)];
        let mut fresh = JourneyCache::default();
        let fresh = fresh.refresh_with_queues(&network, &map, &interchanges, &[service], &queues);
        let cached = cache.refresh_with_queues(&network, &map, &interchanges, &[service], &queues);
        assert_eq!(cached.platforms, fresh.platforms);
        assert_eq!(cached.rides.get(&b), fresh.rides.get(&b));
        for destination in Shape::ALL {
            assert_eq!(
                cached.board(service, destination),
                fresh.board(service, destination)
            );
            assert_eq!(
                cached.would_board(service, 0.5, destination),
                fresh.would_board(service, 0.5, destination)
            );
        }
    }
}

fn ids() -> [Entity; 4] {
    [1, 2, 3, 4].map(Entity::from_bits)
}

#[test]
fn reused_routes_match_fresh_timetables_after_vehicle_and_queue_changes() {
    let (network, map, services) = dense_fixture();
    let interchanges = HashSet::new();
    let mut cache = JourneyCache::default();
    let mut compare = |services: &[Service], queue| {
        let queues = [(services[0].to, queue)];
        let mut fresh = JourneyCache::default();
        let expected = fresh.refresh_with_queues(&network, &map, &interchanges, services, &queues);
        let actual = cache.refresh_with_queues(&network, &map, &interchanges, services, &queues);
        for (station, ..) in &map {
            assert_eq!(
                actual
                    .rides
                    .get(station)
                    .map(Vec::as_slice)
                    .unwrap_or_default(),
                expected
                    .rides
                    .get(station)
                    .map(Vec::as_slice)
                    .unwrap_or_default(),
            );
        }
    };
    let mut train = services[0];
    compare(&[train], 0);
    train.dwell += 3.;
    train.distance = train.length / 2.;
    train.speed = 13.;
    train.full = true;
    train.unload_destinations[Shape::Triangle as usize] = true;
    compare(&[train], 2);
    train.vehicle = crate::game::motion::VehicleKind::Shinkansen.definition();
    compare(&[train], 3);
    train.length += 21.;
    compare(&[train], 4);
    train.active_link = false;
    compare(&[train], 0);
    train.direction *= -1;
    compare(&[train, services[4]], 1);
    compare(&[services[4], train], 0);
    compare(&[services[1]], 2);
}

fn sample(
    network: &Network,
    map: &[(Entity, Shape, Vec2)],
    line: usize,
    from: Entity,
    to: Entity,
    direction: i8,
) -> Service {
    Service {
        active_link: true,
        entity: Entity::from_bits(100 + line as u64),
        line,
        from,
        to,
        direction,
        distance: 0.,
        dwell: STATION_DWELL,
        length: crate::game::tracks::path_for(network, line, from, to, |entity| {
            map.iter()
                .find(|(id, _, _)| *id == entity)
                .map(|(_, _, point)| *point)
        })
        .unwrap()
        .length(),
        speed: 0.,
        vehicle: crate::game::motion::VehicleKind::Locomotive.definition(),
        full: false,
        unload_destinations: [false; 10],
        load: 0,
    }
}
#[test]
fn available_detour_is_rejected_for_an_imminent_express_but_taken_if_the_express_is_far_away() {
    let [a, b, c, d] = ids();
    let map = [
        (a, Shape::Circle, Vec2::ZERO),
        (b, Shape::Triangle, Vec2::new(0., 200.)),
        (c, Shape::Square, Vec2::new(260., 0.)),
        (d, Shape::Star, Vec2::new(260., 200.)),
    ];
    let mut network = Network::default();
    network.lines[0].stops = vec![a, b, d, c];
    network.lines[1].stops = vec![a, c];
    let detour = sample(&network, &map, 0, a, b, 1);
    let mut express = sample(&network, &map, 1, c, a, -1);
    express.dwell = 0.;
    express.distance = express.length - TRAIN_SPEED;
    let mut journeys = Journeys::build(&network, &map, &HashSet::new(), &[detour, express]);
    assert!(!journeys.board(detour, Shape::Square));
    express.dwell = 20.;
    express.distance = 0.;
    let mut journeys = Journeys::build(&network, &map, &HashSet::new(), &[detour, express]);
    assert!(journeys.board(detour, Shape::Square));
    assert!(
        !crate::game::pathfinding::Routing::build(&network, &map).progresses(a, b, Shape::Square)
    );
    let mut journeys = Journeys::build(&network, &map, &HashSet::new(), &[detour]);
    assert!(
        journeys.board(detour, Shape::Square),
        "Unstaffed express must not create phantom service"
    );
}

#[test]
fn refreshing_capacity_invalidates_choices_without_rebuilding_the_network_snapshot() {
    let [a, b, c, d] = ids();
    let map = [
        (a, Shape::Circle, Vec2::ZERO),
        (b, Shape::Triangle, Vec2::new(0., 200.)),
        (c, Shape::Square, Vec2::new(260., 0.)),
        (d, Shape::Star, Vec2::new(260., 200.)),
    ];
    let mut network = Network::default();
    network.lines[0].stops = vec![a, b, d, c];
    network.lines[1].stops = vec![a, c];
    let detour = sample(&network, &map, 0, a, b, 1);
    let mut express = sample(&network, &map, 1, c, a, -1);
    express.dwell = 0.;
    express.distance = express.length - TRAIN_SPEED;
    let mut journeys = Journeys::build(&network, &map, &HashSet::new(), &[detour, express]);
    assert!(!journeys.board(detour, Shape::Square));
    for full in [true, false, true, false] {
        express.full = full;
        let services = [detour, express];
        journeys.refresh_services(&services);
        let mut fresh = Journeys::build(&network, &map, &HashSet::new(), &services);
        assert_eq!(journeys.board(detour, Shape::Square), full);
        for service in services {
            for destination in Shape::ALL {
                assert_eq!(
                    journeys.board(service, destination),
                    fresh.board(service, destination)
                );
            }
        }
    }
}
#[test]
fn periodic_departures_have_no_fixed_prediction_horizon_and_a_full_initial_departure_can_be_skipped()
 {
    let ride = Ride {
        arrival_slot: 0,
        train: ids()[0],
        to: ids()[1],
        departure: 1.,
        travel: 1.,
        period: Some(4.),
        full_initial: false,
        no_known_vacancy: false,
    };
    assert_eq!(ride.departure_after(1000., false), Some(1001.));
    let full = Ride {
        departure: 0.,
        period: Some(10.),
        full_initial: true,
        ..ride
    };
    assert_eq!(full.departure_after(0., false), Some(10.));
    assert_eq!(full.departure_after(0., true), Some(0.));
    assert_eq!(
        Ride {
            period: None,
            ..ride
        }
        .departure_after(2., false),
        None
    );
}
fn timetable<const N: usize>(
    shapes: [(Entity, Shape); N],
    rides: impl IntoIterator<Item = (Entity, Vec<Ride>)>,
) -> Journeys {
    let map = shapes.map(|(id, shape)| (id, shape, Vec2::ZERO));
    let mut journeys = Journeys::build(&Network::default(), &map, &HashSet::new(), &[]);
    let mut slots = HashMap::new();
    for (from, mut departures) in rides {
        for ride in &mut departures {
            let next = slots.len() + 1;
            ride.arrival_slot = *slots.entry((ride.to, ride.train)).or_insert(next);
        }
        journeys.rides.insert(from, departures);
    }
    journeys.slots = slots.len() + 1;
    journeys
}

#[test]
fn tight_connections_are_penalized_but_continuing_on_the_same_train_is_not() {
    let [a, x, c, _] = ids();
    let one = Entity::from_bits(100);
    let two = Entity::from_bits(101);
    let direct = Entity::from_bits(102);
    let ride = |train, to, departure, travel| Ride {
        arrival_slot: 0,
        train,
        to,
        departure,
        travel,
        period: Some(100.),
        full_initial: false,
        no_known_vacancy: false,
    };
    let mut journeys = timetable(
        [(a, Shape::Circle), (x, Shape::Triangle), (c, Shape::Square)],
        [
            (a, vec![ride(one, x, 0., 30.), ride(direct, c, 0., 50.)]),
            (x, vec![ride(two, c, 31., 1.)]),
        ],
    );
    assert_eq!(journeys.earliest(a, None, 0., Shape::Square), 50.);
    journeys.rides.get_mut(&x).unwrap()[0].train = one;
    assert_eq!(journeys.earliest(a, None, 0., Shape::Square), 32.);
}

#[test]
fn converging_rides_choose_the_earliest_arrival_and_searches_do_not_leak_state() {
    let [a, b, c, d] = ids();
    let train = Entity::from_bits(100);
    let ride = |to, departure, travel| Ride {
        arrival_slot: 0,
        train,
        to,
        departure,
        travel,
        period: Some(100.),
        full_initial: false,
        no_known_vacancy: false,
    };
    let mut journeys = timetable(
        [
            (a, Shape::Circle),
            (b, Shape::Triangle),
            (c, Shape::Star),
            (d, Shape::Square),
        ],
        [
            (a, vec![ride(b, 0., 30.), ride(c, 0., 5.)]),
            (c, vec![ride(b, 6., 1.)]),
            (b, vec![ride(d, 8., 1.)]),
        ],
    );
    assert_eq!(journeys.earliest(a, None, 0., Shape::Square), 9.);
    assert_eq!(journeys.earliest(a, None, 0., Shape::Triangle), 7.);
    assert_eq!(journeys.earliest(b, None, 10., Shape::Square), 109.);
    assert!(journeys.earliest(a, None, 0., Shape::Gem).is_infinite());
    assert_eq!(journeys.earliest(a, None, 0., Shape::Square), 9.);
}
#[test]
fn retired_shortcut_offers_no_ride_even_with_both_stations_on_the_revised_route() {
    let [a, b, c, _] = ids();
    let map = [
        (a, Shape::Circle, Vec2::ZERO),
        (b, Shape::Triangle, Vec2::new(130., 0.)),
        (c, Shape::Square, Vec2::new(260., 0.)),
    ];
    let mut network = Network::default();
    network.lines[0] = Line {
        stops: vec![a, b, c],
        closed: false,
    };
    let service = Service {
        active_link: false,
        entity: Entity::from_bits(100),
        line: 0,
        direction: 1,
        from: a,
        to: c,
        distance: 0.,
        dwell: STATION_DWELL,
        length: TrackPath::between(Vec2::ZERO, Vec2::new(260., 0.)).length(),
        speed: 0.,
        vehicle: crate::game::motion::VehicleKind::Locomotive.definition(),
        full: false,
        unload_destinations: [false; 10],
        load: 0,
    };
    let mut journeys = Journeys::build(&network, &map, &HashSet::new(), &[service]);
    assert!(journeys.rides[&a].iter().all(|ride| ride.to != c));
    assert!(journeys.rides[&b].iter().all(|ride| ride.period.is_some()));
    assert!(!journeys.board(service, Shape::Square));
    assert!(!journeys.can_reach(service, Shape::Square));
    assert!(!journeys.would_board(service, 0., Shape::Square));
    assert!(journeys.rides[&c].iter().any(|ride| ride.to == b));
}

fn dense_fixture() -> (Network, Vec<(Entity, Shape, Vec2)>, Vec<Service>) {
    let map = (0..36)
        .map(|index| {
            (
                Entity::from_bits(index + 1),
                Shape::BASIC[index as usize % 3],
                Vec2::new((index % 6) as f32 * 100., (index / 6) as f32 * 100.),
            )
        })
        .collect::<Vec<_>>();
    let mut network = Network {
        unlocked: 7,
        ..default()
    };
    for (line, route) in network.lines.iter_mut().enumerate() {
        route.stops = (0..8).map(|stop| map[(line * 4 + stop) % 36].0).collect();
        route.closed = true;
    }
    let mut services = Vec::new();
    for line in 0..7 {
        for index in 0..4 {
            let route = &network.lines[line];
            let mut service = sample(
                &network,
                &map,
                line,
                route.stops[index],
                route.stops[index + 1],
                1,
            );
            service.entity = Entity::from_bits(100 + line as u64 * 4 + index as u64);
            services.push(service);
        }
    }
    (network, map, services)
}

#[test]
fn arrival_slots_identify_train_and_station_independently_of_direction() {
    let (network, map, services) = dense_fixture();
    let journeys = Journeys::build(&network, &map, &HashSet::new(), &services);
    let mut by_stop = HashMap::new();
    let mut by_slot = HashMap::new();
    for ride in journeys.rides.values().flatten() {
        let key = (ride.to, ride.train);
        let slot = ride.arrival_slot;
        assert!((1..journeys.slots).contains(&slot));
        assert_eq!(*by_stop.entry(key).or_insert(slot), slot);
        assert_eq!(*by_slot.entry(slot).or_insert(key), key);
    }
    assert!(!by_stop.is_empty());
}

#[test]
fn arrival_cache_matches_individual_searches_across_times_trains_and_destination_orders() {
    let (network, map, services) = dense_fixture();
    let mut journeys = Journeys::build(&network, &map, &HashSet::new(), &services);
    for service in services.iter().take(4) {
        for aboard in [None, Some(service.entity)] {
            for ready in [0.0, 11.25] {
                for destination in Shape::ALL.into_iter().rev().chain(Shape::ALL) {
                    let exact = journeys.earliest(service.from, aboard, ready, destination);
                    assert_eq!(
                        journeys.cost(service.from, aboard, ready, destination),
                        exact
                    );
                }
            }
        }
    }
    assert!(journeys.searches.iter().all(|s| s.origin.is_some()));
    journeys.refresh_services(&[]);
    assert!(journeys.searches.iter().all(|s| s.origin.is_none()));
}

#[test]
fn dense_network_forecasts_reuse_decisions_for_identical_waiting_destinations() {
    let (network, map, services) = dense_fixture();
    let mut journeys = Journeys::build(&network, &map, &HashSet::new(), &services);
    for &service in &services {
        for destination in Shape::BASIC {
            let decision = journeys.board(service, destination);
            for _ in 0..50 {
                assert_eq!(journeys.board(service, destination), decision);
            }
        }
    }
    assert_eq!(journeys.decisions.len(), services.len());
}

#[test]
fn a_reverse_loop_forecast_follows_the_running_train_instead_of_assuming_forward_service() {
    let [a, b, c, d] = ids();
    let map = [
        (a, Shape::Circle, Vec2::ZERO),
        (b, Shape::Triangle, Vec2::new(100., 0.)),
        (c, Shape::Square, Vec2::new(100., 100.)),
        (d, Shape::Star, Vec2::new(0., 100.)),
    ];
    let mut network = Network::default();
    network.lines[0] = Line {
        stops: vec![a, b, c, d],
        closed: true,
    };
    let service = sample(&network, &map, 0, a, d, -1);
    let mut journeys = Journeys::build(&network, &map, &HashSet::new(), &[service]);
    assert!(journeys.board(service, Shape::Star));
    assert!(journeys.rides[&a].iter().all(|ride| ride.to == d));
    assert!(journeys.rides[&d].iter().all(|ride| ride.to == c));
}

#[test]
fn full_trains_only_offer_first_cycle_seats_after_a_known_destination_unload() {
    let [a, b, c, _] = ids();
    let map = [
        (a, Shape::Circle, Vec2::ZERO),
        (b, Shape::Triangle, Vec2::new(100., 0.)),
        (c, Shape::Square, Vec2::new(200., 0.)),
    ];
    let mut network = Network::default();
    network.lines[0].stops = vec![a, b, c];
    let mut train = sample(&network, &map, 0, a, b, 1);
    let free = Journeys::build(&network, &map, &HashSet::new(), &[train]).earliest(
        b,
        None,
        0.,
        Shape::Square,
    );
    train.full = true;
    let square = Shape::ALL.iter().position(|s| *s == Shape::Square).unwrap();
    let triangle = Shape::ALL
        .iter()
        .position(|s| *s == Shape::Triangle)
        .unwrap();
    train.unload_destinations[square] = true;
    let blocked = Journeys::build(&network, &map, &HashSet::new(), &[train]).earliest(
        b,
        None,
        0.,
        Shape::Square,
    );
    assert!(
        blocked > free + 1.,
        "A full train must not offer seats at the intermediate triangle"
    );
    train.unload_destinations[triangle] = true;
    let released = Journeys::build(&network, &map, &HashSet::new(), &[train]).earliest(
        b,
        None,
        0.,
        Shape::Square,
    );
    assert!(
        (released - free).abs() < 0.001,
        "One known destination arrival releases a seat"
    );
}

#[test]
fn a_full_loop_without_a_known_unload_does_not_invent_seats_in_later_cycles() {
    let [a, b, c, _] = ids();
    let map = [
        (a, Shape::Circle, Vec2::ZERO),
        (b, Shape::Triangle, Vec2::new(100., 0.)),
        (c, Shape::Square, Vec2::new(100., 100.)),
    ];
    let mut network = Network::default();
    network.lines[0] = Line {
        stops: vec![a, b, c],
        closed: true,
    };
    let mut train = sample(&network, &map, 0, a, b, 1);
    train.full = true;
    train.unload_destinations[Shape::ALL.iter().position(|s| *s == Shape::Star).unwrap()] = true;
    let mut journeys = Journeys::build(&network, &map, &HashSet::new(), &[train]);
    assert!(!journeys.earliest(b, None, 0., Shape::Square).is_finite());
    assert!(
        journeys
            .earliest(b, Some(train.entity), 0., Shape::Square)
            .is_finite()
    );
    train.full = false; // A real transfer releases a seat in the next snapshot.
    let mut released = Journeys::build(&network, &map, &HashSet::new(), &[train]);
    assert!(released.earliest(b, None, 0., Shape::Square).is_finite());
}

#[test]
fn an_available_detour_is_taken_instead_of_waiting_for_unsubstantiated_express_seats() {
    let [a, b, c, d] = ids();
    let map = [
        (a, Shape::Circle, Vec2::ZERO),
        (b, Shape::Triangle, Vec2::new(0., 600.)),
        (c, Shape::Square, Vec2::new(260., 0.)),
        (d, Shape::Star, Vec2::new(260., 600.)),
    ];
    let mut network = Network::default();
    network.lines[0].stops = vec![a, b, d, c];
    network.lines[1].stops = vec![a, c];
    let detour = sample(&network, &map, 0, a, b, 1);
    let mut express = sample(&network, &map, 1, c, a, -1);
    express.dwell = 0.;
    express.distance = express.length - TRAIN_SPEED;
    express.full = true;
    express.unload_destinations[Shape::ALL
        .iter()
        .position(|s| *s == Shape::Pentagon)
        .unwrap()] = true;
    let mut journeys = Journeys::build(&network, &map, &HashSet::new(), &[detour, express]);
    assert!(journeys.board(detour, Shape::Square));
    express.full = false;
    let mut journeys = Journeys::build(&network, &map, &HashSet::new(), &[detour, express]);
    assert!(!journeys.board(detour, Shape::Square));
}

#[test]
fn future_loading_uses_native_depth_buckets_while_live_service_keeps_its_pending_time() {
    for depth in [0, 1, 2] {
        assert_eq!(forecast_loading_delay(depth, 0), 0.);
        assert_eq!(forecast_loading_delay(depth, 1), 0.875);
        assert_eq!(forecast_loading_delay(depth, 2), 1.75);
        assert_eq!(forecast_loading_delay(depth, 3), 1.75);
        assert_eq!(forecast_loading_delay(depth, 4), 3.5);
        assert_eq!(forecast_loading_delay(depth, 100), 3.5);
    }
    assert_eq!(forecast_loading_delay(3, 0), 3.5);
    let [a, b, _, _] = ids();
    let map = [
        (a, Shape::Circle, Vec2::ZERO),
        (b, Shape::Square, Vec2::new(130., 0.)),
    ];
    let mut network = Network::default();
    network.lines[0].stops = vec![a, b];
    let mut service = sample(&network, &map, 0, a, b, 1);
    service.dwell = 2.05;
    let expected = service.arrival();
    let mut cache = JourneyCache::default();
    let first = cache
        .refresh_with_queues(&network, &map, &HashSet::new(), &[service], &[])
        .rides[&a][0]
        .departure;
    let loaded = cache.refresh_with_queues(&network, &map, &HashSet::new(), &[service], &[(b, 60)]);
    assert_eq!(loaded.rides[&a][0].departure, first);
    assert!((expected - service.dwell - service.travel_time(130., 0.)).abs() < 1e-6);
}

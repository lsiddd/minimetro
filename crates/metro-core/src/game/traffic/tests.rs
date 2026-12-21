use super::*;
use crate::game::geometry::TrackPath;
fn vehicle(entity: u64, from: Entity, to: Entity, distance: f32) -> VehiclePosition {
    VehiclePosition {
        entity: Entity::from_bits(entity),
        track_revision: 0,
        line: 0,
        direction: 1,
        from,
        to,
        distance,
        length: 130.,
        carriages: 0,
    }
}
#[test]
fn following_accounts_for_carriages_and_station_boundaries() {
    let [a, b, c] = [
        Entity::from_bits(1),
        Entity::from_bits(2),
        Entity::from_bits(3),
    ];
    let mut network = Network::default();
    network.lines[0].stops = vec![a, b, c];
    let follower = vehicle(10, a, b, 100.);
    let mut leader = vehicle(11, b, c, 80.);
    leader.carriages = 2;
    let frame = TrafficFrame(vec![follower.clone(), leader]);
    let allowance = frame.allowance(
        &follower,
        &network,
        &mut RouteLengths::default(),
        |_| None,
        10.,
    );
    assert_eq!(allowance, 110. - HEADWAY - 2. * CARRIAGE_SPACING);
}
#[test]
fn opposite_directions_and_other_colours_do_not_block_each_other() {
    let a = Entity::from_bits(1);
    let b = Entity::from_bits(2);
    let follower = vehicle(10, a, b, 10.);
    let mut other = vehicle(11, a, b, 12.);
    other.direction = -1;
    let frame = TrafficFrame(vec![other.clone()]);
    assert!(
        frame
            .allowance(
                &follower,
                &Network::default(),
                &mut RouteLengths::default(),
                |_| None,
                1.
            )
            .is_infinite()
    );
    other.direction = 1;
    other.line = 1;
    let frame = TrafficFrame(vec![other]);
    assert!(
        frame
            .allowance(
                &follower,
                &Network::default(),
                &mut RouteLengths::default(),
                |_| None,
                1.
            )
            .is_infinite()
    );
}
#[test]
fn closed_loop_following_wraps_without_confusing_a_train_with_itself() {
    let [a, b, c] = [
        Entity::from_bits(1),
        Entity::from_bits(2),
        Entity::from_bits(3),
    ];
    let mut network = Network::default();
    network.lines[0] = crate::game::network::Line {
        stops: vec![a, b, c],
        closed: true,
    };
    let follower = vehicle(10, c, a, 120.);
    let leader = vehicle(11, a, b, 40.);
    let frame = TrafficFrame(vec![follower.clone(), leader]);
    assert_eq!(
        frame.allowance(
            &follower,
            &network,
            &mut RouteLengths::default(),
            |_| None,
            10.
        ),
        50. - HEADWAY
    );
    let frame = TrafficFrame(vec![follower.clone()]);
    assert!(
        frame
            .allowance(
                &follower,
                &network,
                &mut RouteLengths::default(),
                |_| None,
                10.
            )
            .is_infinite()
    );
}

#[test]
fn coincident_departures_choose_one_leader_independently_of_query_order() {
    let a = Entity::from_bits(1);
    let b = Entity::from_bits(2);
    let first = vehicle(10, a, b, 0.);
    let second = vehicle(11, a, b, 0.);
    for vehicles in [
        vec![first.clone(), second.clone()],
        vec![second.clone(), first.clone()],
    ] {
        let frame = TrafficFrame(vehicles);
        assert!(
            frame
                .allowance(
                    &first,
                    &Network::default(),
                    &mut RouteLengths::default(),
                    |_| None,
                    1.
                )
                .is_infinite()
        );
        assert_eq!(
            frame.allowance(
                &second,
                &Network::default(),
                &mut RouteLengths::default(),
                |_| None,
                1.
            ),
            0.
        );
    }
}

#[test]
fn a_loaded_follower_waits_for_a_dwelling_consist_then_resumes_without_losing_riders() {
    use crate::game::fleet::Fleet;
    use crate::game::passengers::Onboard;
    use crate::game::passengers::Passenger;
    use crate::game::passengers::PassengerDemand;
    use crate::game::passengers::PassengerStats;
    use crate::game::passengers::PassengersPlugin;
    use crate::game::passengers::StationQueue;
    use crate::game::simulation::SimulationPlugin;
    use crate::game::state::GameState;
    use crate::game::state::GameStatePlugin;
    use crate::game::stations::Shape;
    use crate::game::stations::Station;
    use bevy::{state::app::StatesPlugin, time::TimeUpdateStrategy};
    use std::time::Duration;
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
        1. / 60.,
    )));
    app.world_mut().resource_mut::<PassengerDemand>().enabled = false;
    let ids = [
        (Shape::Circle, Vec2::ZERO),
        (Shape::Triangle, Vec2::new(130., 0.)),
        (Shape::Square, Vec2::new(130., 130.)),
    ]
    .map(|(shape, position)| app.world_mut().spawn(Station { shape, position }).id());
    app.world_mut().resource_mut::<Network>().lines[0].stops = ids.to_vec();
    for _ in 0..3 {
        app.update();
    }
    let world = app.world_mut();
    let leader = world
        .query_filtered::<Entity, With<Train>>()
        .single(world)
        .unwrap();
    {
        let mut train = world.get_mut::<Train>(leader).unwrap();
        train.distance = 120.;
        train.dwell = 0.5;
    }
    world.get_mut::<RollingStock>(leader).unwrap().carriages = 2;
    world.get_mut::<Onboard>(leader).unwrap().capacity = 18;
    world.get_mut::<Onboard>(leader).unwrap().passengers = vec![Passenger::new(Shape::Square); 6];
    world.resource_mut::<PassengerStats>().generated = 6;
    world.resource_mut::<Fleet>().carriages = 2;
    let leg = RailLeg {
        from: ids[0],
        to: ids[1],
        path: TrackPath::between(Vec2::ZERO, Vec2::new(130., 0.)),
    };
    let follower = world
        .spawn((
            Train {
                track_revision: 0,
                line: 0,
                distance: 10.,
                direction: 1,
                dwell: 0.,
            },
            leg,
            Transform::default(),
        ))
        .id();
    let clearance = HEADWAY + 2. * CARRIAGE_SPACING;
    for frame in 0..600 {
        app.update();
        let world = app.world_mut();
        let arc = |entity| {
            let train = world.get::<Train>(entity).unwrap();
            let leg = world.get::<RailLeg>(entity).unwrap();
            if train.direction != 1 {
                return None;
            }
            if leg.from == ids[0] && leg.to == ids[1] {
                Some(train.distance)
            } else if leg.from == ids[1] && leg.to == ids[2] {
                Some(130. + train.distance)
            } else {
                None
            }
        };
        if let (Some(front), Some(back)) = (arc(leader), arc(follower)) {
            assert!(
                front - back >= clearance - 0.001,
                "frame {frame}: {front} - {back}"
            );
        }
        if frame == 20 {
            assert!(
                (10. ..=120. - clearance).contains(&world.get::<Train>(follower).unwrap().distance)
            );
        }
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
        assert_eq!(
            world.resource::<PassengerStats>().generated,
            world.resource::<PassengerStats>().delivered + (queued + aboard) as u64
        );
    }
    assert_eq!(app.world().resource::<PassengerStats>().delivered, 6);
}

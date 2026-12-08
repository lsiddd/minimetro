//! Growth changes station identity in place while the production simulation runs.
use super::*;
use crate::game::{
    network::Network,
    passengers::{Onboard, Passenger, PassengerDemand, PassengerStats, PassengersPlugin},
    simulation::{RailLeg, SimulationPlugin, Train},
    state::{GameState, GameStatePlugin},
};
use bevy::{state::app::StatesPlugin, time::TimeUpdateStrategy};
use std::time::Duration;

#[test]
fn replacement_coin_covers_all_basic_shapes_and_never_overwrites_a_special() {
    let stations = Shape::ALL
        .into_iter()
        .enumerate()
        .map(|(index, shape)| (Entity::from_bits(index as u64 + 1), shape))
        .collect::<Vec<_>>();
    for shape in Shape::SPECIAL {
        let mut generator = CityGenerator::seeded(42);
        let mut hits = [0; 3];
        for _ in 0..4096 {
            if let Some(entity) = generator.replacement_target(shape, stations.iter().copied()) {
                let index = stations.iter().position(|(id, _)| *id == entity).unwrap();
                assert!(index < 3, "A special station was selected");
                hits[index] += 1;
            }
        }
        if matches!(shape, Shape::Star | Shape::Cross | Shape::Wedge) {
            assert!(hits.iter().all(|count| *count > 500));
            assert!((1800..2300).contains(&hits.iter().sum::<usize>()));
        } else {
            assert_eq!(hits, [0; 3]);
        }
    }
    let mut a = CityGenerator::seeded(42);
    let mut b = CityGenerator::seeded(42);
    for _ in 0..128 {
        assert_eq!(
            a.replacement_target(Shape::Star, stations.iter().copied()),
            b.replacement_target(Shape::Star, stations.iter().rev().copied())
        );
    }
    assert!(
        a.replacement_target(Shape::Cross, std::iter::empty())
            .is_none()
    );
}

#[test]
fn live_replacement_preserves_routes_upgrades_queues_and_moving_riders() {
    for original in Shape::BASIC {
        for replacement in [Shape::Star, Shape::Cross, Shape::Wedge] {
            let mut app = App::new();
            app.add_plugins((
                crate::test_support::minimal_plugins(),
                StatesPlugin,
                GameStatePlugin,
                SimulationPlugin,
                PassengersPlugin,
            ))
            .init_resource::<Network>()
            .init_resource::<Terrain>()
            .init_resource::<CityGenerator>()
            .insert_state(GameState::Playing)
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
                1. / 60.,
            )))
            .add_systems(
                FixedUpdate,
                grow_city
                    .in_set(StationGrowthSet)
                    .run_if(crate::game::state::simulation_running),
            );
            let world = app.world_mut();
            world.resource_mut::<PassengerDemand>().enabled = false;
            let target = world
                .spawn((
                    Station {
                        shape: original,
                        position: Vec2::ZERO,
                    },
                    StationQueue {
                        capacity: crate::game::interchanges::INTERCHANGE_CAPACITY,
                        passengers: [Passenger::new(Shape::Diamond); 2].into(),
                        ..default()
                    },
                    Overcrowding { seconds: 12. },
                    crate::game::interchanges::Interchange,
                    crate::game::creative::StationDemand::Busy,
                ))
                .id();
            let mut others = Vec::new();
            for (index, shape) in Shape::SPECIAL
                .into_iter()
                .filter(|shape| *shape != replacement)
                .enumerate()
            {
                others.push(
                    world
                        .spawn(Station {
                            shape,
                            position: Vec2::new(130. * (index + 1) as f32, 0.),
                        })
                        .id(),
                );
            }
            world.resource_mut::<Network>().lines[0].stops = vec![others[0], target];
            let path = crate::game::geometry::TrackPath::between(Vec2::new(130., 0.), Vec2::ZERO);
            let train = world
                .spawn((
                    Train {
                        track_revision: 0,
                        line: 0,
                        distance: 50.,
                        direction: 1,
                        dwell: 0.,
                    },
                    RailLeg {
                        from: others[0],
                        to: target,
                        path,
                    },
                    Onboard {
                        passengers: vec![Passenger::new(original), Passenger::new(replacement)],
                        capacity: 6,
                    },
                    Transform::default(),
                ))
                .id();
            world.resource_mut::<PassengerStats>().generated = 4;
            app.update();
            let world = app.world_mut();
            {
                let mut generator = world.resource_mut::<CityGenerator>();
                generator.random = Random::seeded(1);
                const PATTERNS: &[crate::game::growth::GrowthPattern] =
                    &[crate::game::growth::GrowthPattern {
                        days: 1,
                        randomness: 0.,
                        types: &[SpawnKind::Special],
                    }];
                generator.growth = GrowthScheduler::with_patterns(1, PATTERNS, 0);
                generator
                    .growth
                    .tick(crate::game::state::DAY_SECONDS - 1. / 120.);
            }
            app.update();
            let world = app.world_mut();
            assert_eq!(world.query::<&Station>().iter(world).count(), 7);
            assert_eq!(world.get::<Station>(target).unwrap().shape, replacement);
            assert_eq!(world.get::<Station>(target).unwrap().position, Vec2::ZERO);
            assert!(
                world
                    .get::<crate::game::interchanges::Interchange>(target)
                    .is_some()
            );
            assert_eq!(
                *world
                    .get::<crate::game::creative::StationDemand>(target)
                    .unwrap(),
                crate::game::creative::StationDemand::Busy
            );
            assert_eq!(world.get::<StationQueue>(target).unwrap().capacity, 18);
            assert_eq!(
                world.get::<StationQueue>(target).unwrap().passengers.len(),
                2
            );
            assert!(
                world
                    .get::<StationQueue>(target)
                    .unwrap()
                    .passengers
                    .iter()
                    .all(|p| p.destination == Shape::Diamond)
            );
            assert!(world.get::<Overcrowding>(target).unwrap().seconds > 11.9);
            assert_eq!(
                world.resource::<Network>().lines[0].stops,
                vec![others[0], target]
            );
            assert!(world.get::<Train>(train).unwrap().distance >= 50.);
            assert_eq!(world.get::<RailLeg>(train).unwrap().to, target);
            assert_eq!(world.get::<Onboard>(train).unwrap().passengers.len(), 2);
            assert!(
                world
                    .resource::<crate::game::pathfinding::Routing>()
                    .cost(others[0], replacement)
                    .is_finite()
            );
            assert!(
                world
                    .resource::<crate::game::pathfinding::Routing>()
                    .cost(others[0], original)
                    .is_infinite()
            );
            for _ in 0..500 {
                app.update();
            }
            let world = app.world_mut();
            assert_eq!(
                world.resource::<PassengerStats>().delivered,
                1,
                "Only the new shape is delivered at the transformed stop"
            );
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
                4
            );
        }
    }
}

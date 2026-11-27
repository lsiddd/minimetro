//! Native train queue with coupled cars, station dwell, curves and real passengers.
use crate::artifacts;
use crate::scenario;
use bevy::{
    app::AppExit,
    input::InputSystems,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
    time::TimeUpdateStrategy,
};
use mini_metro::{
    application::settings::AudioSettings,
    game::{
        fleet::{CARRIAGE_SPACING, Fleet, RollingStock, TrainTrail},
        geometry::TrackPath,
        network::Network,
        passengers::{Onboard, Passenger, PassengerDemand, PassengerStats, StationQueue},
        simulation::{RailLeg, STATION_DWELL, Train},
        state::{GameClock, GameState, SessionStatus},
        stations::{Shape, Station},
        terrain::Terrain,
        traffic::HEADWAY,
    },
};
use std::time::Duration;
#[derive(Resource, Default)]
struct Scenario {
    ids: Vec<Entity>,
    leader: Option<Entity>,
    follower: Option<Entity>,
    captures: usize,
    paused_clock: f64,
}
pub fn scenario_main() {
    mini_metro::build_app()
        .add_plugins(scenario::SupportPlugin)
        .insert_state(GameState::Playing)
        .insert_resource(SessionStatus { started: true })
        .insert_resource(AudioSettings {
            enabled: false,
            ..default()
        })
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
            100,
        )))
        .init_resource::<Scenario>()
        .add_systems(PreUpdate, drive.after(InputSystems).run_if(scenario::ready))
        .run();
}
fn spawn_vehicle(
    world: &mut World,
    ids: &[Entity],
    edge: (usize, usize),
    distance: f32,
    dwell: f32,
    carriages: usize,
    passengers: Vec<Passenger>,
) -> Entity {
    let (from, to) = edge;
    let a = world.get::<Station>(ids[from]).unwrap().position;
    let b = world.get::<Station>(ids[to]).unwrap().position;
    let path = TrackPath::between(a, b);
    let (position, angle) = path.sample(distance);
    let mut trail = TrainTrail::default();
    if from == 1 {
        let start = world.get::<Station>(ids[0]).unwrap().position;
        let previous = TrackPath::between(start, a);
        for index in 0..=280 {
            let (position, angle) = previous.sample(index as f32);
            trail.record(if index == 0 { 0. } else { 1. }, position, angle);
        }
    } else {
        for index in 0..=distance as usize {
            let (position, angle) = path.sample(index as f32);
            trail.record(if index == 0 { 0. } else { 1. }, position, angle);
        }
    }
    world
        .spawn((
            Train {
                line: 0,
                distance,
                direction: 1,
                dwell,
            },
            RailLeg {
                from: ids[from],
                to: ids[to],
                path,
            },
            RollingStock { carriages },
            Onboard {
                passengers,
                capacity: 6 * (1 + carriages),
            },
            trail,
            Transform::from_translation(position.extend(4.))
                .with_rotation(Quat::from_rotation_z(angle)),
            Visibility::default(),
        ))
        .id()
}
fn capture(world: &mut World, path: &'static str) {
    world.spawn(Screenshot::primary_window()).observe(
        move |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
            artifacts::save(&event.image, path);
            scenario.captures += 1;
        },
    );
}
fn verify(world: &mut World) {
    let scenario = world.resource::<Scenario>();
    let (Some(leader), Some(follower)) = (scenario.leader, scenario.follower) else {
        return;
    };
    let ids = &scenario.ids;
    let arc = |entity| {
        let train = world.get::<Train>(entity).unwrap();
        let leg = world.get::<RailLeg>(entity).unwrap();
        if train.direction != 1 {
            return None;
        }
        if leg.from == ids[0] && leg.to == ids[1] {
            Some(train.distance)
        } else if leg.from == ids[1] && leg.to == ids[2] {
            Some(280. + train.distance)
        } else {
            None
        }
    };
    if let (Some(a), Some(b)) = (arc(leader), arc(follower)) {
        assert!(
            a - b >= HEADWAY + 2. * CARRIAGE_SPACING - 0.001,
            "Train overtook or clipped a carriage: {a} - {b}"
        );
    }
    let queued: usize = world
        .query::<&StationQueue>()
        .iter(world)
        .map(|queue| queue.passengers.len())
        .sum();
    let riding: usize = world
        .query::<&Onboard>()
        .iter(world)
        .map(|onboard| onboard.passengers.len())
        .sum();
    let stats = world.resource::<PassengerStats>();
    assert_eq!(stats.generated, stats.delivered + (queued + riding) as u64);
}
fn drive(world: &mut World) {
    world.resource_scope(|world, mut flow: Mut<scenario::Flow>| advance_scenario(world, &mut flow));
}

fn advance_scenario(world: &mut World, flow: &mut scenario::Flow) {
    scenario::focus(world);
    let stage = flow.step(&[
        "configure city",
        "press Space",
        "release Space",
        "record frozen state",
        "capture traffic queue",
        "press Space (2)",
        "release Space (2)",
        "capture traffic curve",
        "verify deliveries",
    ]);

    if stage != "configure city" {
        verify(world);
    }
    match stage {
        "configure city" => {
            world.resource_mut::<PassengerDemand>().enabled = false;
            let mut old = world.query_filtered::<Entity, Or<(With<Station>, With<Train>)>>();
            let entities = old.iter(world).collect::<Vec<_>>();
            for entity in entities {
                world.despawn(entity);
            }
            *world.resource_mut::<Network>() = default();
            *world.resource_mut::<Terrain>() = default();
            world.resource_mut::<Fleet>().carriages = 2;
            let ids = [
                (Shape::Circle, Vec2::new(-280., -80.)),
                (Shape::Triangle, Vec2::new(0., -80.)),
                (Shape::Square, Vec2::new(180., 120.)),
            ]
            .map(|(shape, position)| world.spawn(Station { shape, position }).id());
            world.resource_mut::<Network>().lines[0].stops = ids.to_vec();
            // The leader unloads at the middle station long enough for the
            // following train to brake behind the last of its two carriages.
            let leader = spawn_vehicle(
                world,
                &ids,
                (1, 2),
                0.,
                STATION_DWELL,
                2,
                vec![Passenger::new(Shape::Triangle); 6],
            );
            let follower = spawn_vehicle(
                world,
                &ids,
                (0, 1),
                140.,
                0.,
                0,
                vec![Passenger::new(Shape::Square); 2],
            );
            world.resource_mut::<PassengerStats>().generated = 8;
            let mut scenario = world.resource_mut::<Scenario>();
            scenario.ids = ids.to_vec();
            scenario.leader = Some(leader);
            scenario.follower = Some(follower);
        }
        "press Space" => {
            let follower = world.resource::<Scenario>().follower.unwrap();
            await_condition!(
                flow,
                (world.get::<Train>(follower).unwrap().distance
                    - (280.0 - HEADWAY - 2.0 * CARRIAGE_SPACING))
                    .abs()
                    < 0.001
            );

            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::Space);
        }
        "release Space" | "release Space (2)" => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::Space);
        }
        "record frozen state" => {
            await_equal!(
                flow,
                *world.resource::<State<GameState>>().get(),
                GameState::Paused
            );
            world.resource_mut::<Scenario>().paused_clock = world.resource::<GameClock>().elapsed;
        }
        "capture traffic queue" => {
            await_equal!(
                flow,
                *world.resource::<State<GameState>>().get(),
                GameState::Paused
            );
            await_equal!(
                flow,
                world.resource::<GameClock>().elapsed,
                world.resource::<Scenario>().paused_clock
            );
            let follower = world.resource::<Scenario>().follower.unwrap();
            await_condition!(
                flow,
                (world.get::<Train>(follower).unwrap().distance
                    - (280. - HEADWAY - 2. * CARRIAGE_SPACING))
                    .abs()
                    < 0.001
            );
            capture(world, "mini-metro-traffic-queue.png");
        }
        "press Space (2)" => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::Space);
        }
        "capture traffic curve" => {
            let follower = world.resource::<Scenario>().follower.unwrap();
            await_condition!(flow, world.get::<Train>(follower).unwrap().distance > 200.);
            capture(world, "mini-metro-traffic-curve.png");
        }
        "verify deliveries" => {
            scenario::advance_journeys(world);
            await_equal!(flow, world.resource::<PassengerStats>().delivered, 8);
            await_equal!(flow, world.resource::<Scenario>().captures, 2);
            world.write_message(AppExit::Success);
        }
        _ => return,
    }
    flow.advance();
}

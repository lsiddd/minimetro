//! Native demonstration of waiting for an imminent express instead of boarding a detour.
use crate::artifacts;
use crate::scenario;
use bevy::{
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
    time::TimeUpdateStrategy,
};
use mini_metro::{
    application::settings::AudioSettings,
    game::{
        motion::{DECELERATION, braking_distance},
        network::Network,
        passengers::{Onboard, Passenger, PassengerDemand, PassengerStats, StationQueue},
        simulation::{RailLeg, STATION_DWELL, Train, TrainMotion},
        state::{GameState, SessionStatus},
        stations::{Shape, Station},
        terrain::Terrain,
        tracks::path_for,
    },
    presentation::scene::MapCamera,
};
#[derive(Resource, Default)]
struct Scenario {
    origin: Option<Entity>,
    local: Option<Entity>,
    express: Option<Entity>,
    captures: usize,
    expected_distance: f64,
}
fn overflow() -> bool {
    crate::case_args().any(|arg| arg == "--overflow")
}
fn total() -> u64 {
    if overflow() { 8 } else { 6 }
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
        .insert_resource(TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_secs_f64(0.05),
        ))
        .init_resource::<Scenario>()
        .add_systems(
            Update,
            drive
                .after(mini_metro::application::session::SessionActionsSet)
                .run_if(scenario::ready),
        )
        .run();
}
fn capture(world: &mut World, output: &'static str, point: Vec3) {
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
    let (camera, global) = cameras.single(world).unwrap();
    let center = camera.world_to_viewport(global, point).unwrap();
    let mut windows = world.query::<&Window>();
    let center = center * windows.single(world).unwrap().scale_factor();
    world.spawn(Screenshot::primary_window()).observe(
        move |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
            let mut ink = 0;
            for y in center.y as u32 - 12..=center.y as u32 + 12 {
                for x in center.x as u32 - 16..=center.x as u32 + 16 {
                    let color = event.image.get_color_at(x, y).unwrap().to_srgba();
                    if (color.red < 0.4 && color.green < 0.4 && color.blue < 0.4)
                        || color.red.max(color.green).max(color.blue)
                            - color.red.min(color.green).min(color.blue)
                            > 0.35
                    {
                        ink += 1;
                    }
                }
            }
            assert!(ink > 10, "Expected rendered queue or occupied express");
            artifacts::save(&event.image, output);
            scenario.captures += 1;
        },
    );
}
fn conserved(world: &mut World) {
    let waiting: usize = world
        .query::<&StationQueue>()
        .iter(world)
        .map(|queue| queue.passengers.len())
        .sum();
    let riding: usize = world
        .query::<&Onboard>()
        .iter(world)
        .map(|onboard| onboard.passengers.len())
        .sum();
    assert_eq!(
        world.resource::<PassengerStats>().delivered + (waiting + riding) as u64,
        total()
    );
}
fn drive(world: &mut World) {
    world.resource_scope(|world, mut flow: Mut<scenario::Flow>| advance_scenario(world, &mut flow));
}

fn advance_scenario(world: &mut World, flow: &mut scenario::Flow) {
    scenario::focus(world);
    let stage = flow.step(&[
        "configure local and express journey",
        "capture initial boarding choice",
        "capture loaded express",
        "verify all deliveries and distance",
    ]);

    if stage != "configure local and express journey" {
        conserved(world);
    }
    match stage {
        "configure local and express journey" => {
            let old = world
                .query_filtered::<Entity, With<Station>>()
                .iter(world)
                .collect::<Vec<_>>();
            for entity in old {
                world.despawn(entity);
            }
            *world.resource_mut::<Terrain>() = Terrain { river: None };
            world.resource_mut::<PassengerDemand>().enabled = false;
            let ids = [
                (Shape::Circle, Vec2::new(-260., -100.)),
                (Shape::Triangle, Vec2::new(0., 100.)),
                (Shape::Square, Vec2::new(260., -100.)),
            ]
            .map(|(shape, position)| world.spawn(Station { shape, position }).id());
            world.resource_mut::<Network>().lines[0].stops = ids.to_vec();
            world.resource_mut::<Network>().lines[1].stops = vec![ids[0], ids[2]];
            let path_length = |line, from, to| {
                path_for(world.resource::<Network>(), line, from, to, |entity| {
                    world.get::<Station>(entity).map(|s| s.position)
                })
                .unwrap()
                .length() as f64
            };
            let expected = 6. * path_length(1, ids[0], ids[2])
                + if overflow() {
                    2. * (path_length(0, ids[0], ids[1]) + path_length(0, ids[1], ids[2]))
                } else {
                    0.
                };
            world.resource_mut::<Scenario>().expected_distance = expected;
            let mut trains = Vec::new();
            // For overflow the local approaches from the intermediate station.
            // Its passengers can choose it after the express has actually filled.
            let local_route = if overflow() {
                (0, ids[1], ids[0], -1)
            } else {
                (0, ids[0], ids[1], 1)
            };
            let express_route = if overflow() {
                (1, ids[0], ids[2], 1)
            } else {
                (1, ids[2], ids[0], -1)
            };
            for (line, from, to, direction) in [local_route, express_route] {
                let path = path_for(world.resource::<Network>(), line, from, to, |entity| {
                    world.get::<Station>(entity).map(|station| station.position)
                })
                .unwrap();
                // The approaching express is one second from stopping at the origin.
                let approaching = line == 1 && !overflow();
                let motion = if approaching {
                    TrainMotion {
                        speed: DECELERATION,
                        stop_at_next: true,
                        ..default()
                    }
                } else {
                    TrainMotion::default()
                };
                let distance = if approaching {
                    path.length() - braking_distance(motion.speed)
                } else {
                    0.
                };
                let (point, angle) = path.sample(distance);
                trains.push(
                    world
                        .spawn((
                            Train {
                                track_revision: 0,
                                line,
                                distance,
                                direction,
                                dwell: if approaching { 0. } else { STATION_DWELL },
                            },
                            motion,
                            RailLeg { from, to, path },
                            Transform::from_translation(point.extend(4.))
                                .with_rotation(Quat::from_rotation_z(angle)),
                            Visibility::default(),
                        ))
                        .id(),
                );
            }
            world
                .get_mut::<StationQueue>(ids[0])
                .unwrap()
                .passengers
                .extend(std::iter::repeat_n(
                    Passenger::new(Shape::Square),
                    total() as usize,
                ));
            world.resource_mut::<PassengerStats>().generated = total();
            world.resource_mut::<Scenario>().origin = Some(ids[0]);
            world.resource_mut::<Scenario>().local = Some(trains[0]);
            world.resource_mut::<Scenario>().express = Some(trains[1]);
        }
        "capture initial boarding choice" => {
            if overflow() {
                scenario::advance_journeys(world);
                let origin = world.resource::<Scenario>().origin.unwrap();
                let local = world.resource::<Scenario>().local.unwrap();
                let express = world.resource::<Scenario>().express.unwrap();
                await_condition!(
                    flow,
                    world
                        .get::<StationQueue>(origin)
                        .unwrap()
                        .passengers
                        .is_empty()
                );
                await_equal!(
                    flow,
                    world.get::<Onboard>(local).unwrap().passengers.len(),
                    2
                );
                await_equal!(
                    flow,
                    world.get::<Onboard>(express).unwrap().passengers.len(),
                    6
                );
                // Keep both loaded trains in view during the two GPU readbacks.
                let tick = world.resource::<Time<Fixed>>().timestep();
                world.insert_resource(TimeUpdateStrategy::ManualDuration(tick));
                capture(
                    world,
                    "mini-metro-journey-overflow.png",
                    world.get::<Transform>(local).unwrap().translation,
                );
            } else {
                let origin = world.resource::<Scenario>().origin.unwrap();
                await_condition!(flow, scenario::queue_revealed(world, origin));
                let local = world.resource::<Scenario>().local.unwrap();
                await_equal!(
                    flow,
                    world.get::<StationQueue>(origin).unwrap().passengers.len(),
                    6
                );
                await_condition!(
                    flow,
                    world.get::<Onboard>(local).unwrap().passengers.is_empty()
                );
                capture(
                    world,
                    "mini-metro-journey-wait.png",
                    world.get::<Station>(origin).unwrap().position.extend(3.)
                        + Vec3::new(45., 8., 0.),
                );
            }
        }
        "capture loaded express" => {
            let express = world.resource::<Scenario>().express.unwrap();
            let local = world.resource::<Scenario>().local.unwrap();
            await_equal!(
                flow,
                world.get::<Onboard>(express).unwrap().passengers.len(),
                6
            );
            await_equal!(
                flow,
                world.get::<Onboard>(local).unwrap().passengers.len(),
                if overflow() { 2 } else { 0 }
            );
            capture(
                world,
                if overflow() {
                    "mini-metro-journey-overflow-moving.png"
                } else {
                    "mini-metro-journey-express.png"
                },
                world.get::<Transform>(express).unwrap().translation,
            );
        }
        "verify all deliveries and distance" => {
            scenario::advance_journeys(world);
            await_equal!(flow, world.resource::<PassengerStats>().delivered, total());
            let distance = world.resource::<PassengerStats>().delivered_distance;
            let expected = world.resource::<Scenario>().expected_distance;
            assert!(
                (distance - expected).abs() < 0.15,
                "Delivered passenger-distance {distance} differs from track distance {expected}"
            );
            await_equal!(flow, world.resource::<Scenario>().captures, 2);
            flow.finish();
        }
        _ => return,
    }
    flow.advance();
}

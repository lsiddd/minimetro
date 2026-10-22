//! Native demonstration of waiting for an imminent express instead of boarding a detour.
#[path = "support/artifacts.rs"]
mod artifacts;
use bevy::{
    app::AppExit,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
    time::TimeUpdateStrategy,
};
use mini_metro::{
    application::settings::AudioSettings,
    game::{
        network::Network,
        passengers::{Onboard, Passenger, PassengerDemand, PassengerStats, StationQueue},
        simulation::{RailLeg, STATION_DWELL, TRAIN_SPEED, Train},
        state::{GameState, SessionStatus},
        stations::{Shape, Station},
        terrain::Terrain,
        tracks::path_for,
    },
    presentation::scene::MapCamera,
};
#[derive(Resource, Default)]
struct Scenario {
    frame: usize,
    origin: Option<Entity>,
    local: Option<Entity>,
    express: Option<Entity>,
    captures: usize,
    expected_distance: f64,
}
fn overflow() -> bool {
    std::env::args().any(|arg| arg == "--overflow")
}
fn total() -> u64 {
    if overflow() { 8 } else { 6 }
}
fn main() {
    mini_metro::build_app()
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
            drive.after(mini_metro::application::session::SessionActionsSet),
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
                    if color.red < 0.4 && color.green < 0.4 && color.blue < 0.4 {
                        ink += 1;
                    }
                }
            }
            assert!(ink > 10, "Expected rendered queue or occupied express");
            event
                .image
                .clone()
                .try_into_dynamic()
                .unwrap()
                .save(artifacts::path(output))
                .unwrap();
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
    world.resource_mut::<Scenario>().frame += 1;
    let frame = world.resource::<Scenario>().frame;
    if frame > 20 {
        conserved(world);
    }
    match frame {
        20 => {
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
                .length as f64
            };
            let expected = 6. * path_length(1, ids[0], ids[2])
                + if overflow() {
                    2. * (path_length(0, ids[0], ids[1]) + path_length(0, ids[1], ids[2]))
                } else {
                    0.
                };
            world.resource_mut::<Scenario>().expected_distance = expected;
            let mut trains = Vec::new();
            let express_route = if overflow() {
                (1, ids[0], ids[2], 1)
            } else {
                (1, ids[2], ids[0], -1)
            };
            for (line, from, to, direction) in [(0, ids[0], ids[1], 1), express_route] {
                let path = path_for(world.resource::<Network>(), line, from, to, |entity| {
                    world.get::<Station>(entity).map(|station| station.position)
                })
                .unwrap();
                let distance = if line == 0 || overflow() {
                    0.
                } else {
                    path.length - TRAIN_SPEED * 0.3
                };
                let (point, angle) = path.sample(distance);
                trains.push(
                    world
                        .spawn((
                            Train {
                                line,
                                distance,
                                direction,
                                dwell: if line == 0 || overflow() {
                                    STATION_DWELL
                                } else {
                                    0.
                                },
                            },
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
        24 if overflow() => {
            let origin = world.resource::<Scenario>().origin.unwrap();
            let local = world.resource::<Scenario>().local.unwrap();
            let express = world.resource::<Scenario>().express.unwrap();
            assert!(
                world
                    .get::<StationQueue>(origin)
                    .unwrap()
                    .passengers
                    .is_empty()
            );
            assert_eq!(world.get::<Onboard>(local).unwrap().passengers.len(), 2);
            assert_eq!(world.get::<Onboard>(express).unwrap().passengers.len(), 6);
            capture(
                world,
                "/tmp/mini-metro-journey-overflow.png",
                world.get::<Transform>(local).unwrap().translation,
            );
        }
        24 => {
            let origin = world.resource::<Scenario>().origin.unwrap();
            let local = world.resource::<Scenario>().local.unwrap();
            assert_eq!(
                world.get::<StationQueue>(origin).unwrap().passengers.len(),
                6
            );
            assert!(world.get::<Onboard>(local).unwrap().passengers.is_empty());
            capture(
                world,
                "/tmp/mini-metro-journey-wait.png",
                world.get::<Station>(origin).unwrap().position.extend(3.) + Vec3::new(45., 8., 0.),
            );
        }
        55 => {
            let express = world.resource::<Scenario>().express.unwrap();
            let local = world.resource::<Scenario>().local.unwrap();
            assert_eq!(world.get::<Onboard>(express).unwrap().passengers.len(), 6);
            assert_eq!(
                world.get::<Onboard>(local).unwrap().passengers.len(),
                if overflow() { 2 } else { 0 }
            );
            capture(
                world,
                if overflow() {
                    "/tmp/mini-metro-journey-overflow-moving.png"
                } else {
                    "/tmp/mini-metro-journey-express.png"
                },
                world.get::<Transform>(express).unwrap().translation,
            );
        }
        240 | 280 if frame == if overflow() { 280 } else { 240 } => {
            assert_eq!(world.resource::<PassengerStats>().delivered, total());
            assert!(
                (world.resource::<PassengerStats>().delivered_distance
                    - world.resource::<Scenario>().expected_distance)
                    .abs()
                    < 0.15,
                "Completed trip distances differ from the actual tracks"
            );
            assert_eq!(world.resource::<Scenario>().captures, 2);
            println!(
                "Verified {} passengers, correct local/express allocation, rendered vehicles and complete delivery without loss",
                total()
            );
            world.write_message(AppExit::Success);
        }
        _ => {}
    }
}

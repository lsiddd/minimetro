//! Verifies lane pixels, reverse running, input projection, legacy rails and tunnel accounting.
#[path = "support/artifacts.rs"]
mod artifacts;
use bevy::{
    app::AppExit,
    input::InputSystems,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
    time::TimeUpdateStrategy,
};
use mini_metro::{
    application::{session::SessionAction, settings::AudioSettings},
    game::{
        fleet::Fleet,
        geometry::TrackPath,
        network::{LINE_COLORS, Network},
        passengers::{Onboard, Passenger, PassengerDemand, PassengerStats, StationQueue},
        simulation::{RailLeg, Train},
        state::{GameState, SessionStatus},
        stations::{CityGenerator, Shape, Station},
        terrain::{River, Terrain, TunnelBudget, TunnelUsage},
        tracks::path_for,
    },
    presentation::{
        input::PointerState,
        interaction::UiButton,
        scene::MapCamera,
        vehicle_input::{VehicleDragState, VehicleTarget},
    },
};
use std::time::Duration;
#[derive(Resource, Default)]
struct Scenario {
    frame: u32,
    ids: Vec<Entity>,
    captures: usize,
    old_blue: Option<TrackPath>,
    last_red: Option<(Entity, Entity, f32, f32)>,
}
fn main() {
    mini_metro::build_app()
        .insert_state(GameState::Playing)
        .insert_resource(SessionStatus { started: true })
        .insert_resource(AudioSettings {
            enabled: false,
            ..default()
        })
        .insert_resource(CityGenerator::seeded(17))
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            0.05,
        )))
        .init_resource::<Scenario>()
        .add_systems(PreUpdate, drive.after(InputSystems))
        .run();
}
fn path(world: &World, line: usize, from: usize, to: usize) -> TrackPath {
    let ids = &world.resource::<Scenario>().ids;
    path_for(
        world.resource::<Network>(),
        line,
        ids[from],
        ids[to],
        |entity| world.get::<Station>(entity).map(|station| station.position),
    )
    .unwrap()
}
fn point(world: &mut World, position: Vec2) {
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
    let (camera, global) = cameras.single(world).unwrap();
    let cursor = camera
        .world_to_viewport(global, position.extend(0.))
        .unwrap();
    let mut windows = world.query::<&mut Window>();
    let mut window = windows.single_mut(world).unwrap();
    let window = window.bypass_change_detection();
    window.focused = true;
    window.set_cursor_position(Some(cursor));
}
fn press(world: &mut World, position: Vec2) {
    point(world, position);
    world
        .resource_mut::<ButtonInput<MouseButton>>()
        .press(MouseButton::Left);
}
fn press_button(world: &mut World, action: SessionAction) {
    let position = world
        .query::<(&UiButton, &GlobalTransform)>()
        .iter(world)
        .find(|(button, _)| button.action == action)
        .expect("The stock button must be present")
        .1
        .translation()
        .truncate();
    press(world, position);
}
fn pixels(world: &mut World, points: &[(Vec2, Option<Color>)]) -> Vec<(Vec2, Option<Color>)> {
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
    let (camera, global) = cameras.single(world).unwrap();
    let logical = points
        .iter()
        .map(|(point, color)| {
            (
                camera.world_to_viewport(global, point.extend(1.)).unwrap(),
                *color,
            )
        })
        .collect::<Vec<_>>();
    let mut windows = world.query::<&Window>();
    let scale = windows.single(world).unwrap().scale_factor();
    logical
        .into_iter()
        .map(|(point, color)| (point * scale, color))
        .collect()
}
fn capture(world: &mut World, path: &'static str, probes: Vec<(Vec2, Option<Color>)>) {
    let probes = pixels(world, &probes);
    world.spawn(Screenshot::primary_window()).observe(
        move |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
            for (point, expected) in &probes {
                let actual = event
                    .image
                    .get_color_at(point.x as u32, point.y as u32)
                    .unwrap()
                    .to_srgba();
                if let Some(expected) = expected {
                    let expected = expected.to_srgba();
                    assert!(
                        (actual.red - expected.red).abs()
                            + (actual.green - expected.green).abs()
                            + (actual.blue - expected.blue).abs()
                            < 0.25,
                        "Missing parallel lane at {point:?}: {actual:?}"
                    );
                } else {
                    assert!(
                        actual.red > 0.9 && actual.green > 0.9 && actual.blue > 0.9,
                        "An obsolete blue rail remains at {point:?}"
                    );
                }
            }
            event
                .image
                .clone()
                .try_into_dynamic()
                .unwrap()
                .save(artifacts::path(path))
                .unwrap();
            scenario.captures += 1;
        },
    );
}
fn verify(world: &mut World) {
    let mut trains = world.query::<(&Train, &RailLeg, &Transform)>();
    let mut red = None;
    for (train, leg, transform) in trains.iter(world) {
        assert!(
            leg.path
                .sample(train.distance)
                .0
                .distance(transform.translation.truncate())
                < 0.01
        );
        if train.line == 0 {
            red = Some((leg.from, leg.to, train.distance, train.dwell));
        }
    }
    if let (Some(before), Some(after)) = (world.resource::<Scenario>().last_red, red)
        && before.0 == after.0
        && before.1 == after.1
        && before.3 == 0.
        && after.3 == 0.
    {
        assert!(
            (after.2 - before.2 - 3.25).abs() < 0.01,
            "Lane geometry must preserve constant speed"
        );
    }
    world.resource_mut::<Scenario>().last_red = red;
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
    let stats = world.resource::<PassengerStats>();
    assert_eq!(stats.generated, stats.delivered + (queued + aboard) as u64);
}
fn drive(world: &mut World) {
    world.resource_mut::<Scenario>().frame += 1;
    let frame = world.resource::<Scenario>().frame;
    if frame > 21 {
        verify(world);
    }
    if matches!(frame, 105 | 143 | 172) {
        world
            .resource_mut::<ButtonInput<MouseButton>>()
            .release(MouseButton::Left);
    }
    match frame {
        20 => {
            world.resource_mut::<PassengerDemand>().enabled = false;
            let mut old = world.query_filtered::<Entity, Or<(With<Station>, With<Train>)>>();
            let old = old.iter(world).collect::<Vec<_>>();
            for entity in old {
                world.despawn(entity);
            }
            *world.resource_mut::<Network>() = default();
            *world.resource_mut::<Terrain>() = Terrain {
                river: Some(River {
                    centers: vec![Vec2::new(-1000., 0.), Vec2::new(1000., 0.)],
                    half_width: 15.,
                    ..default()
                }),
            };
            let ids = [
                (Shape::Circle, Vec2::new(-300., -140.)),
                (Shape::Triangle, Vec2::new(100., 100.)),
                (Shape::Square, Vec2::new(300., 100.)),
                (Shape::Star, Vec2::new(-280., 160.)),
            ]
            .map(|(shape, position)| world.spawn(Station { shape, position }).id());
            world.resource_mut::<Scenario>().ids = ids.to_vec();
            {
                let mut network = world.resource_mut::<Network>();
                network.lines[0].stops = ids[..3].to_vec();
                network.lines[1].stops = ids[..2].to_vec();
                network.lines[2].stops = vec![ids[1], ids[0]];
            }
            world
                .get_mut::<StationQueue>(ids[0])
                .unwrap()
                .passengers
                .extend([Passenger::new(Shape::Triangle); 8]);
            world.resource_mut::<PassengerStats>().generated = 8;
        }
        50 => {
            assert_eq!(world.resource::<TunnelUsage>().used, 3);
        }
        100 => {
            let probes = (0..3)
                .map(|line| {
                    let lane = path(world, line, 0, 1);
                    (lane.sample(lane.length * 0.4).0, Some(LINE_COLORS[line]))
                })
                .collect();
            capture(world, "/tmp/mini-metro-parallel.png", probes);
        }
        101 => {
            world.resource_mut::<Fleet>().carriages = 1;
        }
        102 => press_button(world, SessionAction::AttachCarriage),
        103 => {
            let mut trains = world.query::<(&Train, &Transform)>();
            let yellow = trains
                .iter(world)
                .find(|(train, _)| train.line == 1)
                .unwrap()
                .1
                .translation
                .truncate();
            let blue = path(world, 2, 0, 1);
            let distance = blue.project(yellow).0;
            point(world, blue.sample(distance).0);
        }
        104 => {
            let target = world
                .resource::<VehicleDragState>()
                .drag
                .unwrap()
                .target
                .unwrap();
            let VehicleTarget::Train(entity) = target else {
                panic!("Expected a carriage target");
            };
            assert_eq!(
                world.get::<Train>(entity).unwrap().line,
                2,
                "Adjacent yellow locomotive must not steal a blue-lane drop"
            );
        }
        108 => {
            let mut trains = world.query::<(&Train, &mini_metro::game::fleet::RollingStock)>();
            assert_eq!(
                trains
                    .iter(world)
                    .find(|(train, _)| train.line == 2)
                    .unwrap()
                    .1
                    .carriages,
                1
            );
            assert_eq!(
                trains
                    .iter(world)
                    .find(|(train, _)| train.line == 1)
                    .unwrap()
                    .1
                    .carriages,
                0
            );
        }
        130 => {
            world.resource_mut::<Fleet>().locomotives = 4;
        }
        140 => press_button(world, SessionAction::DeployTrain),
        141 => {
            let lane = path(world, 2, 1, 0);
            point(world, lane.sample(lane.length * 0.65).0);
        }
        142 => {
            assert!(
                matches!(world.resource::<VehicleDragState>().drag.unwrap().target, Some(VehicleTarget::Rail(target)) if target.line == 2)
            );
        }
        145 => {
            let mut trains = world.query::<(&Train, &RailLeg)>();
            assert_eq!(trains.iter(world).count(), 4);
            let expected = path(world, 2, 1, 0);
            assert!(
                trains
                    .iter(world)
                    .filter(|(train, _)| train.line == 2)
                    .all(|(_, leg)| leg.path.points == expected.points)
            );
        }
        160 => {
            world.resource_mut::<TunnelBudget>().total = 5;
        }
        170 => {
            let lane = path(world, 2, 1, 0);
            world.resource_mut::<Scenario>().old_blue = Some(lane.clone());
            press(world, lane.sample(lane.length * 0.3).0);
        }
        171 => {
            assert_eq!(
                world
                    .resource::<PointerState>()
                    .draft
                    .as_ref()
                    .unwrap()
                    .line,
                2
            );
            let station = world.resource::<Scenario>().ids[3];
            point(world, world.get::<Station>(station).unwrap().position);
        }
        175 => {
            let ids = &world.resource::<Scenario>().ids;
            assert_eq!(
                world.resource::<Network>().lines[2].stops,
                vec![ids[1], ids[3], ids[0]]
            );
            assert_eq!(
                world.resource::<TunnelUsage>().used,
                4,
                "Occupied old crossing remains reserved"
            );
        }
        500 => {
            assert_eq!(world.resource::<PassengerStats>().delivered, 8);
            assert_eq!(world.resource::<TunnelUsage>().used, 3);
            let old = world
                .resource::<Scenario>()
                .old_blue
                .as_ref()
                .unwrap()
                .clone();
            let candidates = [0.35, 0.4, 0.45].map(|fraction| old.sample(old.length * fraction).0);
            let mut stations = world.query::<&Station>();
            let route = &world.resource::<Network>().lines[2];
            let current = route
                .stops
                .windows(2)
                .map(|pair| {
                    path_for(world.resource::<Network>(), 2, pair[0], pair[1], |entity| {
                        world.get::<Station>(entity).map(|station| station.position)
                    })
                    .unwrap()
                })
                .collect::<Vec<_>>();
            let probes = candidates
                .into_iter()
                .filter(|point| {
                    stations
                        .iter(world)
                        .all(|station| station.position.distance(*point) > 35.)
                        && current.iter().all(|path| path.project(*point).1 > 12.)
                })
                .map(|point| (point, None))
                .collect::<Vec<_>>();
            assert!(!probes.is_empty());
            capture(world, "/tmp/mini-metro-parallel-edited.png", probes);
        }
        530 => {
            assert_eq!(world.resource::<Scenario>().captures, 2);
            println!(
                "Verified three parallel colours on a curve, train alignment/speed, reversed blue lane, locomotive/carriage lane hit testing, route selection, conserved passengers and old crossing release"
            );
            world.write_message(AppExit::Success);
        }
        _ => {}
    }
}

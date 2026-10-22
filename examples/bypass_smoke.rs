//! Native hollow bypass pixels, explicit reconnection and passenger conservation.
#[path = "support/artifacts.rs"]
mod artifacts;
use bevy::{
    app::AppExit,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
};
use mini_metro::{
    application::settings::Appearance,
    game::{
        network::{LINE_COLORS, Network},
        passengers::{Onboard, Passenger, PassengerDemand, PassengerStats, StationQueue},
        state::{GameState, SessionStatus},
        stations::{Shape, Station},
        terrain::Terrain,
    },
    presentation::scene::MapCamera,
};
#[derive(Resource, Default)]
struct Scenario {
    frame: usize,
    stations: Vec<Entity>,
    captures: usize,
}
fn main() {
    mini_metro::build_app()
        .insert_state(GameState::Paused)
        .insert_resource(SessionStatus { started: true })
        .insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_millis(50),
        ))
        .init_resource::<Scenario>()
        .add_systems(PreUpdate, select.after(bevy::input::InputSystems))
        .add_systems(
            Update,
            drive.after(mini_metro::application::session::SessionActionsSet),
        )
        .run();
}
fn capture(world: &mut World, hollow: bool, night: bool) {
    let appearance = *world.resource::<Appearance>();
    let ids = world.resource::<Scenario>().stations.clone();
    let center = world.get::<Station>(ids[2]).unwrap().position;
    let origin = world.get::<Station>(ids[0]).unwrap().position;
    let network = world.resource::<Network>();
    let to = if hollow { ids[1] } else { ids[2] };
    let path = mini_metro::game::tracks::path_for(network, 0, ids[0], to, |entity| {
        world.get::<Station>(entity).map(|s| s.position)
    })
    .unwrap();
    let distance = path.project(center).0;
    let (gap, angle) = path.sample(distance - 24.);
    let edge = gap + Vec2::from_angle(angle).perp() * 2.5;
    let probes = [
        (
            gap,
            if hollow {
                appearance.background()
            } else {
                LINE_COLORS[0]
            },
        ),
        (edge, LINE_COLORS[0]),
        (path.sample(distance - 60.).0, LINE_COLORS[0]),
        (origin + Vec2::Y * 22., LINE_COLORS[0]),
        (
            center + Vec2::Y * 22.,
            if hollow {
                appearance.background()
            } else {
                LINE_COLORS[0]
            },
        ),
    ];
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
    let (camera, transform) = cameras.single(world).unwrap();
    let probes = probes.map(|(point, color)| {
        (
            camera
                .world_to_viewport(transform, point.extend(2.))
                .unwrap(),
            color,
        )
    });
    let dpi = world
        .query::<&Window>()
        .single(world)
        .unwrap()
        .scale_factor();
    world.spawn(Screenshot::primary_window()).observe(
        move |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
            for (point, expected) in probes {
                let point = point * dpi;
                let actual = event
                    .image
                    .get_color_at(point.x as u32, point.y as u32)
                    .unwrap()
                    .to_srgba();
                let expected = expected.to_srgba();
                assert!(
                    (actual.red - expected.red).abs() < 0.06
                        && (actual.green - expected.green).abs() < 0.06
                        && (actual.blue - expected.blue).abs() < 0.06,
                    "Incorrect bypass pixel at {point:?}: {actual:?} expected {expected:?}"
                );
            }
            let base = if !hollow {
                "/tmp/mini-metro-bypass-connected.png"
            } else if night {
                "/tmp/mini-metro-bypass-night.png"
            } else {
                "/tmp/mini-metro-bypass-day.png"
            };
            let output = if std::env::args().any(|arg| arg == "--curve") {
                base.replace(".png", "-curve.png")
            } else {
                base.to_owned()
            };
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
fn drive(world: &mut World) {
    let frame = {
        let mut s = world.resource_mut::<Scenario>();
        s.frame += 1;
        s.frame
    };
    match frame {
        5 => {
            let old = world
                .query_filtered::<Entity, With<Station>>()
                .iter(world)
                .collect::<Vec<_>>();
            for e in old {
                world.despawn(e);
            }
            *world.resource_mut::<Terrain>() = Terrain { river: None };
            world.resource_mut::<PassengerDemand>().enabled = false;
            let curve = std::env::args().any(|arg| arg == "--curve");
            let a = Vec2::new(-150., if curve { -80. } else { 0. });
            let b = Vec2::new(150., if curve { 80. } else { 0. });
            let path = mini_metro::game::geometry::TrackPath::between(a, b);
            let center = if curve {
                path.points[path.points.len() / 2]
            } else {
                Vec2::ZERO
            };
            let stations = [
                (Shape::Circle, a),
                (Shape::Square, b),
                (Shape::Triangle, center),
            ]
            .map(|(shape, position)| world.spawn(Station { shape, position }).id());
            world.resource_mut::<Network>().lines[0].stops = vec![stations[0], stations[1]];
            world.resource_mut::<Scenario>().stations = stations.to_vec();
        }
        60 => capture(world, true, false),
        100 => world.resource_mut::<Appearance>().night = true,
        130 => capture(world, true, true),
        160 => {
            world.resource_mut::<Appearance>().night = false;
            let s = world.resource::<Scenario>().stations.clone();
            world.resource_mut::<Network>().lines[0].stops = vec![s[0], s[2], s[1]];
        }
        200 => capture(world, false, false),
        220 => {
            assert!(
                !world
                    .resource::<mini_metro::presentation::input::PointerState>()
                    .highlight_line
            );
            assert_eq!(
                *world.resource::<State<GameState>>().get(),
                GameState::Paused
            );
        }
        230 => {
            let s = world.resource::<Scenario>().stations.clone();
            world.resource_mut::<Network>().lines[0].stops = vec![s[0], s[1]];
            world
                .get_mut::<StationQueue>(s[0])
                .unwrap()
                .passengers
                .extend([
                    Passenger::new(Shape::Square),
                    Passenger::new(Shape::Triangle),
                ]);
            world.resource_mut::<PassengerStats>().generated = 2;
            world
                .resource_mut::<NextState<GameState>>()
                .set(GameState::Playing);
        }
        400 => {
            let s = world.resource::<Scenario>().stations.clone();
            assert_eq!(world.resource::<Scenario>().captures, 3);
            assert_eq!(world.resource::<PassengerStats>().delivered, 1);
            assert_eq!(world.get::<StationQueue>(s[0]).unwrap().passengers.len(), 1);
            assert!(
                world
                    .get::<StationQueue>(s[2])
                    .unwrap()
                    .passengers
                    .is_empty()
            );
            let riding = world
                .query::<&Onboard>()
                .iter(world)
                .map(|o| o.passengers.len())
                .sum::<usize>();
            assert_eq!(riding, 0);
            assert_eq!(world.resource::<Network>().lines[0].stops, vec![s[0], s[1]]);
            println!(
                "Verified hollow bypass edges/day/night, solid explicit connection, unchanged stops and both passengers conserved"
            );
            world.write_message(AppExit::Success);
        }
        _ => {}
    }
}

fn select(world: &mut World, mut frame: Local<usize>) {
    *frame += 1;
    match *frame {
        30 => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Digit1),
        31 => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(KeyCode::Digit1),
        215 => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Escape),
        216 => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(KeyCode::Escape),
        _ => {}
    }
}

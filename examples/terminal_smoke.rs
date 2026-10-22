//! Drag both coloured terminal handles and inspect their transverse bars by pixels.
#[path = "support/artifacts.rs"]
mod artifacts;
use bevy::{
    app::AppExit,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
};
use mini_metro::{
    game::{
        network::Network,
        state::GameState,
        stations::{Shape, Station},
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
        .insert_state(GameState::Playing)
        .init_resource::<Scenario>()
        .add_systems(PreUpdate, drive.after(bevy::input::InputSystems))
        .run();
}
fn pointer(world: &mut World, point: Vec2) {
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
    let (camera, transform) = cameras.single(world).unwrap();
    let cursor = camera
        .world_to_viewport(transform, point.extend(5.))
        .unwrap();
    let mut windows = world.query::<&mut Window>();
    let mut window = windows.single_mut(world).unwrap();
    window.focused = true;
    window.set_cursor_position(Some(cursor));
}
fn drive(world: &mut World) {
    world.resource_mut::<Scenario>().frame += 1;
    let frame = world.resource::<Scenario>().frame;
    if frame == 20 {
        let old = world
            .query_filtered::<Entity, With<Station>>()
            .iter(world)
            .collect::<Vec<_>>();
        for entity in old {
            world.despawn(entity);
        }
        world
            .resource_mut::<mini_metro::game::passengers::PassengerDemand>()
            .enabled = false;
        *world.resource_mut::<mini_metro::game::terrain::Terrain>() = default();
        let ids = [
            (Shape::Circle, Vec2::new(-180., 60.)),
            (Shape::Triangle, Vec2::new(120., 60.)),
            (Shape::Square, Vec2::new(250., -120.)),
            (Shape::Star, Vec2::new(-300., -100.)),
        ]
        .map(|(shape, position)| world.spawn(Station { shape, position }).id());
        world.resource_mut::<Network>().lines[0].stops = ids[..2].to_vec();
        world.resource_mut::<Network>().selected = 1;
        world.resource_mut::<Scenario>().stations = ids.to_vec();
    }
    if frame < 40 {
        return;
    }
    let ids = world.resource::<Scenario>().stations.clone();
    match frame {
        40 | 80 => {
            world.resource_mut::<Network>().selected = 1;
            let station = if frame == 40 { ids[1] } else { ids[0] };
            let terminal = mini_metro::game::terminals::handles(world.resource::<Network>(), |e| {
                world.get::<Station>(e).map(|s| s.position)
            })
            .into_iter()
            .find(|handle| handle.station == station)
            .unwrap();
            pointer(world, terminal.tip);
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .press(MouseButton::Left);
        }
        45 | 85 => assert_eq!(world.resource::<Network>().selected, 0),
        46 => pointer(world, Vec2::new(200., 60.)),
        48 => {
            assert_eq!(world.resource::<Network>().lines[0].stops, ids[..2]);
            assert!(
                world
                    .resource::<mini_metro::presentation::input::PointerState>()
                    .draft
                    .is_some()
            );
            let mut cameras =
                world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
            let (camera, transform) = cameras.single(world).unwrap();
            let point = camera
                .world_to_viewport(transform, Vec3::new(200., 66., 1.))
                .unwrap();
            let mut windows = world.query::<&Window>();
            let scale = windows.single(world).unwrap().scale_factor();
            world.spawn(Screenshot::primary_window()).observe(
                move |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
                    let point = point * scale;
                    let color = event
                        .image
                        .get_color_at(point.x as u32, point.y as u32)
                        .unwrap()
                        .to_srgba();
                    assert!(
                        color.red > 0.7 && color.green < 0.4 && color.blue < 0.4,
                        "Dragged terminal bar missing: {color:?}"
                    );
                    event
                        .image
                        .clone()
                        .try_into_dynamic()
                        .unwrap()
                        .save(artifacts::path("/tmp/mini-metro-terminal-preview.png"))
                        .unwrap();
                    scenario.captures += 1;
                },
            );
        }

        50 | 90 => pointer(
            world,
            world
                .get::<Station>(if frame == 50 { ids[2] } else { ids[3] })
                .unwrap()
                .position,
        ),
        60 | 100 => world
            .resource_mut::<ButtonInput<MouseButton>>()
            .release(MouseButton::Left),
        65 => assert_eq!(world.resource::<Network>().lines[0].stops, ids[..3]),
        110 => {
            assert_eq!(
                world.resource::<Network>().lines[0].stops,
                vec![ids[3], ids[0], ids[1], ids[2]]
            );
            let terminals =
                mini_metro::game::terminals::handles(world.resource::<Network>(), |e| {
                    world.get::<Station>(e).map(|s| s.position)
                });
            let mut cameras =
                world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
            let (camera, transform) = cameras.single(world).unwrap();
            let points = terminals
                .iter()
                .map(|t| {
                    camera
                        .world_to_viewport(transform, (t.tip + t.across * 0.7).extend(1.))
                        .unwrap()
                })
                .collect::<Vec<_>>();
            let mut windows = world.query::<&Window>();
            let scale = windows.single(world).unwrap().scale_factor();
            world.spawn(Screenshot::primary_window()).observe(
                move |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
                    for point in &points {
                        let point = *point * scale;
                        let color = event
                            .image
                            .get_color_at(point.x as u32, point.y as u32)
                            .unwrap()
                            .to_srgba();
                        assert!(
                            color.red > 0.7 && color.green < 0.4 && color.blue < 0.4,
                            "Terminal bar missing: {color:?}"
                        );
                    }
                    event
                        .image
                        .clone()
                        .try_into_dynamic()
                        .unwrap()
                        .save(artifacts::path("/tmp/mini-metro-terminals.png"))
                        .unwrap();
                    scenario.captures += 1;
                },
            );
        }
        140 => {
            assert_eq!(world.resource::<Scenario>().captures, 2);
            println!(
                "Verified both terminal drags, automatic line selection, prepend/append and visible transverse bars"
            );
            world.write_message(AppExit::Success);
        }
        _ => {}
    }
}

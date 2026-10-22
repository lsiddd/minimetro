//! Drag both coloured terminal handles and inspect their transverse bars by pixels.
#[path = "support/artifacts.rs"]
mod artifacts;
#[macro_use]
#[path = "support/scenario.rs"]
mod scenario;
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
    stations: Vec<Entity>,
    captures: usize,
}
fn main() {
    mini_metro::build_app()
        .add_plugins(scenario::SupportPlugin)
        .insert_state(GameState::Playing)
        .init_resource::<Scenario>()
        .add_systems(
            PreUpdate,
            drive
                .after(bevy::input::InputSystems)
                .run_if(scenario::ready),
        )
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
    world.resource_scope(|world, mut flow: Mut<scenario::Flow>| advance_scenario(world, &mut flow));
}

fn advance_scenario(world: &mut World, flow: &mut scenario::Flow) {
    scenario::focus(world);
    let stage = flow.step(&[
        "configure terminal city",
        "take end terminal",
        "verify end selection",
        "move free terminal",
        "capture terminal preview",
        "extend end to station",
        "release end terminal",
        "verify appended stop",
        "take start terminal",
        "verify start selection",
        "extend start to station",
        "release start terminal",
        "capture both terminals",
        "verify terminal captures",
    ]);

    let ids = world.resource::<Scenario>().stations.clone();
    match stage {
        "configure terminal city" => {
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
        "take end terminal" | "take start terminal" => {
            world.resource_mut::<Network>().selected = 1;
            let station = if stage == "take end terminal" {
                ids[1]
            } else {
                ids[0]
            };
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
        "verify end selection" | "verify start selection" => {
            await_equal!(flow, world.resource::<Network>().selected, 0)
        }
        "move free terminal" => pointer(world, Vec2::new(200., 60.)),
        "capture terminal preview" => {
            await_equal!(flow, world.resource::<Network>().lines[0].stops, ids[..2]);
            await_condition!(
                flow,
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
        "extend end to station" | "extend start to station" => pointer(
            world,
            world
                .get::<Station>(if stage == "extend end to station" {
                    ids[2]
                } else {
                    ids[3]
                })
                .unwrap()
                .position,
        ),
        "release end terminal" | "release start terminal" => world
            .resource_mut::<ButtonInput<MouseButton>>()
            .release(MouseButton::Left),
        "verify appended stop" => {
            await_equal!(flow, world.resource::<Network>().lines[0].stops, ids[..3])
        }
        "capture both terminals" => {
            await_equal!(
                flow,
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
        "verify terminal captures" => {
            await_equal!(flow, world.resource::<Scenario>().captures, 2);
            println!(
                "Verified both terminal drags, automatic line selection, prepend/append and visible transverse bars"
            );
            world.write_message(AppExit::Success);
        }
        _ => return,
    }
    flow.advance();
}

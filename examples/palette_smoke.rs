//! Pixel-check all seven alternative rail colours in an actual game window.
use crate::artifacts;
use crate::scenario;
use bevy::{
    app::AppExit,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
};
use mini_metro::presentation::appearance::AppearancePalette;
use mini_metro::{
    application::{session::SessionAction, settings::Appearance},
    game::{network::Network, state::GameState, stations::Station},
    presentation::scene::MapCamera,
};
#[derive(Resource, Default)]
struct Scenario {
    captures: usize,
}
pub fn scenario_main() {
    mini_metro::build_app()
        .add_plugins(scenario::SupportPlugin)
        .insert_state(GameState::Playing)
        .init_resource::<Scenario>()
        .add_systems(
            Update,
            drive
                .after(mini_metro::application::session::SessionActionsSet)
                .run_if(scenario::ready),
        )
        .run();
}
fn capture(world: &mut World, alternative: bool) {
    let city = world
        .resource::<mini_metro::game::maps::MapSelection>()
        .active;
    let appearance = *world.resource::<Appearance>();
    let river_points = if city == mini_metro::game::maps::CityMap::London {
        let river = world
            .resource::<mini_metro::game::terrain::Terrain>()
            .river
            .as_ref()
            .unwrap();
        let x = -300.;
        let y = river.center_y(x);
        Some([Vec2::new(x, y), Vec2::new(x, y + river.width_at(x))])
    } else {
        None
    };
    let world_points = {
        let world_ref = &*world;
        let network = world_ref.resource::<Network>();
        (0..7)
            .map(|line| {
                let path = mini_metro::game::tracks::path_for(
                    network,
                    line,
                    network.lines[line].stops[0],
                    network.lines[line].stops[1],
                    |e| world_ref.get::<Station>(e).map(|s| s.position),
                )
                .unwrap();
                path.sample(path.length() * 0.5).0
            })
            .collect::<Vec<_>>()
    };
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
    let (camera, transform) = cameras.single(world).unwrap();
    let points = world_points
        .into_iter()
        .map(|point| {
            camera
                .world_to_viewport(transform, point.extend(2.))
                .unwrap()
        })
        .collect::<Vec<_>>();
    let water = river_points.map(|points| {
        points.map(|point| {
            camera
                .world_to_viewport(transform, point.extend(-4.))
                .unwrap()
        })
    });
    let mut windows = world.query::<&Window>();
    let scale = windows.single(world).unwrap().scale_factor();
    world.spawn(Screenshot::primary_window()).observe(
        move |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
            let colors = if alternative {
                mini_metro::presentation::palette::ALTERNATIVE
            } else {
                mini_metro::presentation::palette::standard(city)
            };
            for (index, point) in points.iter().enumerate() {
                let point = *point * scale;
                let actual = event
                    .image
                    .get_color_at(point.x as u32, point.y as u32)
                    .unwrap()
                    .to_srgba();
                let expected = colors[index].to_srgba();
                assert!(
                    (actual.red - expected.red).abs() < 0.06
                        && (actual.green - expected.green).abs() < 0.06
                        && (actual.blue - expected.blue).abs() < 0.06,
                    "Line {index}: {actual:?} instead of {expected:?}"
                );
            }
            if let Some(points) = water {
                for (point, base) in points.into_iter().zip([
                    Color::srgb(198. / 255., 231. / 255., 248. / 255.),
                    Color::srgb(106. / 255., 203. / 255., 236. / 255.),
                ]) {
                    let point = point * scale;
                    let actual = event
                        .image
                        .get_color_at(point.x as u32, point.y as u32)
                        .unwrap()
                        .to_srgba();
                    let expected = appearance.color(base).to_srgba();
                    assert!(
                        (actual.red - expected.red).abs() < 0.08
                            && (actual.green - expected.green).abs() < 0.08
                            && (actual.blue - expected.blue).abs() < 0.08,
                        "London water/bank mismatch: {actual:?} vs {expected:?}"
                    );
                }
            }
            event
                .image
                .clone()
                .try_into_dynamic()
                .unwrap()
                .save(artifacts::path(if alternative {
                    "/tmp/mini-metro-alternative-colors.png"
                } else {
                    "/tmp/mini-metro-standard-colors.png"
                }))
                .unwrap();
            scenario.captures += 1;
        },
    );
}
fn drive(world: &mut World) {
    world.resource_scope(|world, mut flow: Mut<scenario::Flow>| advance_scenario(world, &mut flow));
}

fn advance_scenario(world: &mut World, flow: &mut scenario::Flow) {
    scenario::focus(world);
    let stage = flow.step(&[
        "apply fixture change",
        "apply ToggleLineColors",
        "verify state",
        "apply ToggleNight",
        "capture scene",
        "apply ToggleLineColors (2)",
        "capture scene (2)",
        "apply ToggleNight (2)",
        "capture scene (3)",
        "verify state (2)",
    ]);

    match stage {
        "apply fixture change" => {
            if crate::case_args().any(|argument| argument == "--paris") {
                world
                    .resource_mut::<mini_metro::game::maps::MapSelection>()
                    .active = mini_metro::game::maps::CityMap::Paris;
                *world.resource_mut::<mini_metro::game::terrain::Terrain>() =
                    mini_metro::game::maps::CityMap::Paris.terrain();
            }
            if crate::case_args().any(|argument| argument == "--london") {
                world
                    .resource_mut::<mini_metro::game::maps::MapSelection>()
                    .active = mini_metro::game::maps::CityMap::London;
                *world.resource_mut::<mini_metro::game::terrain::Terrain>() =
                    mini_metro::game::maps::CityMap::London.terrain();
            }
            world
                .resource_mut::<mini_metro::game::passengers::PassengerDemand>()
                .enabled = false;
            let mut stations = world.query::<(Entity, &mut Station, &mut Transform)>();
            let mut ids = Vec::new();
            for (index, (entity, mut station, mut transform)) in
                stations.iter_mut(world).enumerate()
            {
                station.position = [
                    Vec2::new(-280., 0.),
                    Vec2::new(280., 0.),
                    Vec2::new(0., 180.),
                ][index];
                transform.translation.x = station.position.x;
                transform.translation.y = station.position.y;
                ids.push(entity);
            }
            let mut network = world.resource_mut::<Network>();
            network.unlocked = 7;
            for line in &mut network.lines {
                line.stops = vec![ids[0], ids[1]];
            }
        }
        "apply ToggleLineColors" | "apply ToggleLineColors (2)" => {
            world.write_message(SessionAction::ToggleLineColors);
        }
        "verify state" => {
            await_condition!(flow, world.resource::<Appearance>().alternative_lines);
            capture(world, true);
        }
        "apply ToggleNight" | "apply ToggleNight (2)" => {
            world.write_message(SessionAction::ToggleNight);
        }
        "capture scene" => capture(world, true),
        "capture scene (2)" | "capture scene (3)" => capture(world, false),
        "verify state (2)" => {
            await_equal!(flow, world.resource::<Scenario>().captures, 4);
            println!(
                "Verified seven rail colours, night compatibility and reversible standard palette by pixels"
            );
            world.write_message(AppExit::Success);
        }
        _ => return,
    }
    flow.advance();
}

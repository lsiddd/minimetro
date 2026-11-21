//! Render every new city's actual menu and initial simulation, checking terrain pixels.
use super::{artifacts, scenario};
use bevy::{
    app::AppExit,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
};
use mini_metro::presentation::appearance::{AppearancePalette, ThemeRole};
use mini_metro::{
    application::{session::SessionAction, settings::Appearance},
    game::{
        maps::{CityMap, MapSelection},
        network::Network,
        passengers::PassengerDemand,
        stations::Station,
        terrain::Terrain,
    },
    presentation::{interaction::UiButton, palette, scene::MapCamera},
};

pub fn advance(world: &mut World, flow: &mut scenario::Flow) {
    let stage = flow.step(&[
        "0:select", "0:menu", "0:start", "0:map", "1:select", "1:menu", "1:start", "1:map",
        "2:select", "2:menu", "2:start", "2:map", "3:select", "3:menu", "3:start", "3:map",
        "4:select", "4:menu", "4:start", "4:map", "finish",
    ]);
    if stage == "finish" {
        println!("Verified five city menus, initial rules, water/land pixels, and palettes");
        world.write_message(AppExit::Success);
        flow.advance();
        return;
    }
    let (index, phase) = stage.split_once(':').unwrap();
    let city = [
        CityMap::NewYork,
        CityMap::Lisbon,
        CityMap::Osaka,
        CityMap::Shanghai,
        CityMap::Lagos,
    ][index.parse::<usize>().unwrap()];
    match phase {
        "select" => {
            world.write_message(SessionAction::Menu);
            if world.resource::<MapSelection>().selected != city {
                world.write_message(SessionAction::NextMap);
                return;
            }
        }
        "menu" => {
            let shown = world
                .query::<&Text2d>()
                .iter(world)
                .any(|text| text.0 == city.rules().description());
            await_condition!(flow, shown);
            assert!(
                world
                    .query::<&Text2d>()
                    .iter(world)
                    .any(|text| text.0 == city.country())
            );
            capture(world, city, true);
        }
        "start" => {
            world.write_message(SessionAction::NewGame);
        }
        "map" => {
            await_equal!(flow, world.resource::<MapSelection>().active, city);
            await_condition!(flow, scenario::stations_revealed(world));
            assert_eq!(
                world.resource::<Network>().unlocked,
                city.rules().initial_lines
            );
            assert_eq!(
                world.query::<&Station>().iter(world).count(),
                city.rules().initial_stations.len()
            );
            world.resource_mut::<PassengerDemand>().enabled = false;
            capture(world, city, false);
        }
        _ => unreachable!(),
    }
    flow.advance();
}

fn capture(world: &mut World, city: CityMap, menu: bool) {
    let terrain = if menu {
        city.terrain()
    } else {
        world.resource::<Terrain>().clone()
    };
    let river = terrain.river.as_ref().unwrap();
    let stations = world
        .query::<&Station>()
        .iter(world)
        .map(|s| s.position)
        .collect::<Vec<_>>();
    let grid = || {
        (-15..=15).flat_map(|x| (-8..=8).map(move |y| Vec2::new(x as f32 * 20., y as f32 * 20.)))
    };
    let unobstructed = |point: &Vec2| {
        menu || stations
            .iter()
            .all(|station| point.distance(*station) > 45.)
    };
    let water = grid()
        .filter(unobstructed)
        .find(|point| {
            [
                Vec2::ZERO,
                Vec2::X * 8.,
                -Vec2::X * 8.,
                Vec2::Y * 8.,
                -Vec2::Y * 8.,
            ]
            .iter()
            .all(|offset| river.contains(*point + *offset))
        })
        .unwrap();
    let land = grid()
        .filter(unobstructed)
        .find(|point| terrain.is_land(*point, if menu { 45. } else { 22. }))
        .unwrap();
    let ui_scale = if menu {
        world
            .query::<(&UiButton, &GlobalTransform)>()
            .iter(world)
            .find(|(button, _)| button.action == SessionAction::NextMap && button.size.x > 60.)
            .unwrap()
            .1
            .translation()
            .y
            / -10.
    } else {
        1.
    };
    let appearance = *world.resource::<Appearance>();
    let samples = [
        (water, ThemeRole::Water.color(appearance.night, city)),
        (land, appearance.background()),
    ];
    let dpi = world
        .query::<&Window>()
        .single(world)
        .unwrap()
        .scale_factor();
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
    let (camera, transform) = cameras.single(world).unwrap();
    let mut samples = samples
        .map(|(point, color)| {
            let point = if menu {
                (Vec2::new(330., 30.) + point * 0.17) * ui_scale
            } else {
                point
            };
            (
                camera
                    .world_to_viewport(transform, point.extend(0.))
                    .unwrap()
                    * dpi,
                color,
            )
        })
        .to_vec();
    if menu {
        let first_color =
            Vec2::new(330. - (city.rules().maximum_lines - 1) as f32 * 13., -65.) * ui_scale;
        samples.push((
            camera
                .world_to_viewport(transform, first_color.extend(0.))
                .unwrap()
                * dpi,
            palette::standard(city)[0],
        ));
    }
    let output = artifacts::path(format!(
        "catalogue-{city:?}-{}.png",
        if menu { "menu" } else { "map" }
    ));
    world
        .spawn(Screenshot::primary_window())
        .observe(move |event: On<ScreenshotCaptured>| {
            for (point, expected) in &samples {
                let actual = event
                    .image
                    .get_color_at(point.x as u32, point.y as u32)
                    .unwrap()
                    .to_srgba();
                let expected = expected.to_srgba();
                assert!(
                    (actual.red - expected.red).abs() < 0.04
                        && (actual.green - expected.green).abs() < 0.04
                        && (actual.blue - expected.blue).abs() < 0.04,
                    "{city:?} terrain pixel at {point:?}: {actual:?}, expected {expected:?}"
                );
            }
            event
                .image
                .clone()
                .try_into_dynamic()
                .unwrap()
                .save(&output)
                .unwrap();
        });
}

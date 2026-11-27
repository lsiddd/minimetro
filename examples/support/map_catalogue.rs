//! Render every new city's actual menu and initial simulation, checking terrain pixels.
use super::{artifacts, scenario};
use bevy::{
    app::AppExit,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
};
use mini_metro::presentation::appearance::{AppearancePalette, ThemeRole};
use mini_metro::{
    application::{
        session::{MenuFlow, MenuScreen, SessionAction},
        settings::Appearance,
    },
    game::{
        maps::{CityMap, MapSelection},
        network::Network,
        passengers::PassengerDemand,
        state::GameState,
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
            if *world.resource::<State<GameState>>().get() != GameState::Menu {
                world.write_message(SessionAction::Menu);
                return;
            }
            if world.resource::<MenuFlow>().screen != MenuScreen::Cities {
                world.write_message(SessionAction::ShowCities);
                return;
            }
            if world.resource::<MapSelection>().selected != city {
                world.write_message(SessionAction::NextMap);
                return;
            }
        }
        "menu" => {
            let shown = world
                .query::<&Text2d>()
                .iter(world)
                .any(|text| text.0 == city.rule_hint());
            await_condition!(flow, shown);
            assert!(
                world
                    .query::<&Text2d>()
                    .iter(world)
                    .any(|text| text.0 == city.country())
            );
            capture_terrain(world, city, true, format!("catalogue-{city:?}-menu.png"));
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
            capture_terrain(world, city, false, format!("catalogue-{city:?}-map.png"));
        }
        _ => unreachable!(),
    }
    flow.advance();
}

pub fn capture_terrain(world: &mut World, city: CityMap, menu: bool, output: String) {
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
    // In a compact thumbnail the antialiased bank covers several world units.
    // Check the fill in the deepest visible water, away from shores and islands.
    let (water, _) = grid()
        .filter(unobstructed)
        .filter(|point| river.contains(*point))
        .map(|point| {
            let clearance = river
                .banks()
                .map(|(a, b)| point.distance_squared(Segment2d::new(a, b).closest_point(point)))
                .fold(f32::INFINITY, f32::min);
            (point, clearance)
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .expect("Visible water inside the map sample area");
    let land = grid()
        .filter(unobstructed)
        .find(|point| terrain.is_land(*point, if menu { 45. } else { 22. }))
        .unwrap();
    // All fixed menu anchors share the arrow's transform, including compact layouts.
    let preview_point = if menu {
        let arrow = world
            .query::<(&UiButton, &GlobalTransform)>()
            .iter(world)
            .find(|(button, _)| button.action == SessionAction::NextMap)
            .expect("City navigation must be visible")
            .1;
        Some(*arrow)
    } else {
        None
    };
    let appearance = *world.resource::<Appearance>();
    let samples = [
        (water, ThemeRole::Water.color(appearance.night, city)),
        (
            land,
            if menu {
                ThemeRole::StationInterior.color(appearance.night, city)
            } else {
                appearance.background()
            },
        ),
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
            let point = preview_point.map_or(point, |arrow| {
                arrow
                    .transform_point((Vec2::new(330. - 464., 0.) + point * 0.17).extend(0.))
                    .truncate()
            });
            (
                camera
                    .world_to_viewport(transform, point.extend(0.))
                    .unwrap()
                    * dpi,
                color,
            )
        })
        .to_vec();
    if let Some(arrow) = preview_point {
        let first_color = arrow.transform_point(Vec3::new(
            330. - 464. - (city.rules().maximum_lines - 1) as f32 * 13.,
            -95.,
            0.,
        ));
        samples.push((
            camera.world_to_viewport(transform, first_color).unwrap() * dpi,
            palette::standard(city)[0],
        ));
    }
    world
        .spawn(Screenshot::primary_window())
        .observe(move |event: On<ScreenshotCaptured>| {
            artifacts::save(&event.image, &output);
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
        });
}

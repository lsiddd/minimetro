//! Native pixels for clockwise overload sectors and unobscured station interiors.
use crate::artifacts;
use crate::scenario;
use bevy::{
    app::AppExit,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
};
use mini_metro::presentation::appearance::ThemeRole;
use mini_metro::{
    application::settings::Appearance,
    game::{
        maps::MapSelection,
        state::{GameState, OVERCROWDING_SECONDS, Overcrowding},
        stations::{Shape, Station},
        terrain::Terrain,
    },
    presentation::scene::MapCamera,
};
#[derive(Resource, Default)]
struct Scenario {
    captures: usize,
}
pub fn scenario_main() {
    mini_metro::build_app()
        .add_plugins(scenario::SupportPlugin)
        .insert_state(GameState::Paused)
        .insert_resource(Terrain::default())
        .init_resource::<Scenario>()
        .add_systems(Update, drive.run_if(scenario::ready))
        .run();
}
fn capture(world: &mut World, night: bool) {
    // Sample between the station outline (radius 10.15) and the sector edge (22).
    let offset = 12.;
    let probes = [
        (Vec2::new(-180. + offset, offset), None),
        (
            Vec2::new(-180. - offset, offset),
            Some(ThemeRole::MapBackground),
        ),
        (Vec2::new(-180., 0.), Some(ThemeRole::StationInterior)),
        (Vec2::new(offset, -offset), None),
        (Vec2::new(-offset, offset), Some(ThemeRole::MapBackground)),
        (Vec2::new(180. - offset, offset), None),
        (Vec2::new(180., 0.), Some(ThemeRole::StationInterior)),
    ];
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
    let (camera, transform) = cameras.single(world).unwrap();
    let probes = probes.map(|(p, filled)| {
        (
            camera.world_to_viewport(transform, p.extend(0.)).unwrap(),
            filled,
        )
    });
    let mut windows = world.query::<&Window>();
    let scale = windows.single(world).unwrap().scale_factor();
    let appearance = *world.resource::<Appearance>();
    let city = world.resource::<MapSelection>().active;
    world.spawn(Screenshot::primary_window()).observe(
        move |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
            artifacts::save(
                &event.image,
                if night {
                    "mini-metro-pressure-night.png"
                } else {
                    "mini-metro-pressure-day.png"
                },
            );
            for (p, surface) in probes {
                let p = p * scale;
                let color = event
                    .image
                    .get_color_at(p.x as u32, p.y as u32)
                    .unwrap()
                    .to_srgba();
                let expected = surface
                    .unwrap_or(ThemeRole::MapBackground)
                    .color(appearance.night, city)
                    .to_srgba();
                let difference = (color.red - expected.red).abs()
                    + (color.green - expected.green).abs()
                    + (color.blue - expected.blue).abs();
                if surface.is_none() {
                    assert!(difference > 0.3, "Missing sector: {p:?} {color:?}");
                } else {
                    assert!(
                        difference < 0.07,
                        "Sector obscures free area/station: {p:?} {color:?}"
                    );
                }
            }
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
        "capture scene",
        "verify state",
        "capture scene (2)",
        "verify state (2)",
    ]);

    match stage {
        "apply fixture change" => {
            let mut stations = world.query_filtered::<Entity, With<Station>>();
            let old = stations.iter(world).collect::<Vec<_>>();
            for entity in old {
                world.despawn(entity);
            }
            for (x, fraction) in [(-180., 0.25), (0., 0.75), (180., 1.)] {
                world.spawn((
                    Station {
                        shape: Shape::Circle,
                        position: Vec2::new(x, 0.),
                    },
                    Overcrowding {
                        seconds: fraction * OVERCROWDING_SECONDS,
                    },
                ));
            }
        }
        "capture scene" => {
            await_condition!(flow, scenario::stations_revealed(world));
            capture(world, false);
        }
        "verify state" => {
            await_equal!(flow, world.resource::<Scenario>().captures, 1);
            world.resource_mut::<Appearance>().night = true;
        }
        "capture scene (2)" => capture(world, true),
        "verify state (2)" => {
            await_equal!(flow, world.resource::<Scenario>().captures, 2);
            let mut pressures = world.query::<&Overcrowding>();
            let mut values = pressures.iter(world).map(|p| p.seconds).collect::<Vec<_>>();
            values.sort_by(f32::total_cmp);
            await_equal!(
                flow,
                values,
                vec![
                    0.25 * OVERCROWDING_SECONDS,
                    0.75 * OVERCROWDING_SECONDS,
                    OVERCROWDING_SECONDS
                ]
            );
            world.write_message(AppExit::Success);
        }
        _ => return,
    }
    flow.advance();
}

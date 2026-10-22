//! Native pixels for clockwise overload sectors and unobscured station interiors.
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
        state::{GameState, OVERCROWDING_SECONDS, Overcrowding},
        stations::{Shape, Station},
    },
    presentation::scene::MapCamera,
};
#[derive(Resource, Default)]
struct Scenario {
    frame: usize,
    captures: usize,
}
fn main() {
    mini_metro::build_app()
        .insert_state(GameState::Paused)
        .init_resource::<Scenario>()
        .add_systems(Update, drive)
        .run();
}
fn capture(world: &mut World, night: bool) {
    let probes = [
        (Vec2::new(-180. + 20., 20.), true),
        (Vec2::new(-180. - 20., 20.), false),
        (Vec2::new(-180., 0.), false),
        (Vec2::new(20., -20.), true),
        (Vec2::new(-20., 20.), false),
        (Vec2::new(180. - 20., 20.), true),
        (Vec2::new(180., 0.), false),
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
    let background = appearance.background().to_srgba();
    world.spawn(Screenshot::primary_window()).observe(
        move |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
            for (p, filled) in probes {
                let p = p * scale;
                let color = event
                    .image
                    .get_color_at(p.x as u32, p.y as u32)
                    .unwrap()
                    .to_srgba();
                let difference = (color.red - background.red).abs()
                    + (color.green - background.green).abs()
                    + (color.blue - background.blue).abs();
                if filled {
                    assert!(difference > 0.3, "Missing sector: {p:?} {color:?}");
                } else {
                    assert!(
                        difference < 0.07,
                        "Sector obscures free area/station: {p:?} {color:?}"
                    );
                }
            }
            event
                .image
                .clone()
                .try_into_dynamic()
                .unwrap()
                .save(artifacts::path(if night {
                    "/tmp/mini-metro-pressure-night.png"
                } else {
                    "/tmp/mini-metro-pressure-day.png"
                }))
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
        100 => capture(world, false),
        150 => {
            assert_eq!(world.resource::<Scenario>().captures, 1);
            world.resource_mut::<Appearance>().night = true;
        }
        180 => capture(world, true),
        230 => {
            assert_eq!(world.resource::<Scenario>().captures, 2);
            let mut pressures = world.query::<&Overcrowding>();
            let mut values = pressures.iter(world).map(|p| p.seconds).collect::<Vec<_>>();
            values.sort_by(f32::total_cmp);
            assert_eq!(
                values,
                vec![
                    0.25 * OVERCROWDING_SECONDS,
                    0.75 * OVERCROWDING_SECONDS,
                    OVERCROWDING_SECONDS
                ]
            );
            println!(
                "Verified quarter/three-quarter/full clockwise sectors, clear station interiors, frozen pressure and day/night rendering"
            );
            world.write_message(AppExit::Success);
        }
        _ => {}
    }
}

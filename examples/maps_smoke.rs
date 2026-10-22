//! Exercises map selection, resume, restart, and terrain rendering in a real window.
#[path = "support/artifacts.rs"]
mod artifacts;
use bevy::{
    app::AppExit,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
};
use mini_metro::{
    application::session::{SessionAction, SessionActionsSet},
    game::{
        interchanges::{InstallInterchange, InterchangeStock},
        maps::{CityMap, MapSelection},
        passengers::{Passenger, PassengerDemand, PassengerStats, StationQueue},
        state::Overcrowding,
        stations::Shape,
        terrain::{Terrain, TunnelBudget},
    },
};
fn main() {
    mini_metro::build_app()
        .insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_secs_f64(0.05),
        ))
        .add_systems(PreUpdate, navigate.after(bevy::input::InputSystems))
        .add_systems(Update, scenario.after(SessionActionsSet))
        .run();
}
fn scenario(world: &mut World, mut frame: Local<u32>) {
    *frame += 1;
    match *frame {
        5 if std::env::args().any(|arg| arg == "--compact") => {
            let dpi = world
                .query::<&Window>()
                .single(world)
                .unwrap()
                .scale_factor();
            world
                .query_filtered::<&mut Camera, With<mini_metro::presentation::scene::MapCamera>>()
                .single_mut(world)
                .unwrap()
                .viewport = Some(bevy::camera::Viewport {
                physical_size: UVec2::new((640. * dpi) as u32, (480. * dpi) as u32),
                ..default()
            });
        }
        15 => {
            world.write_message(SessionAction::NextMap);
        }
        17 => capture(world, "/tmp/mini-metro-city-transition.png"),
        25 => {
            assert_eq!(world.resource::<MapSelection>().selected, CityMap::London);
            capture(world, "/tmp/mini-metro-map-menu.png");
        }
        35 => {
            world.write_message(SessionAction::NewGame);
        }
        50 => {
            assert_eq!(world.resource::<MapSelection>().active, CityMap::London);
            assert_eq!(
                world
                    .resource::<Terrain>()
                    .river
                    .as_ref()
                    .unwrap()
                    .half_width,
                18.
            );
            assert_eq!(world.resource::<TunnelBudget>().total, 3);
            assert!(
                world
                    .query::<&StationQueue>()
                    .iter(world)
                    .all(|queue| queue.capacity == 6)
            );
            world.resource_mut::<PassengerDemand>().enabled = false;
            capture(world, "/tmp/mini-metro-london.png");
        }
        65 => {
            world.write_message(SessionAction::Menu);
        }
        72 => {
            assert_eq!(
                world.resource::<MapSelection>().selected,
                CityMap::Procedural
            );
            assert_eq!(world.resource::<MapSelection>().active, CityMap::London);
        }
        82 => {
            assert_eq!(world.resource::<MapSelection>().selected, CityMap::Paris);
            assert_eq!(world.resource::<MapSelection>().active, CityMap::London);
        }
        75 => {
            world.write_message(SessionAction::NextMap);
        }
        85 => {
            world.write_message(SessionAction::Resume);
        }
        95 => {
            assert_eq!(world.resource::<MapSelection>().active, CityMap::London);
            world.write_message(SessionAction::Menu);
        }
        100 => {
            assert!(
                world
                    .query::<&Text2d>()
                    .iter(world)
                    .any(|text| text.0 == CityMap::Paris.rules().description())
            );
            capture(world, "/tmp/mini-metro-paris-menu.png");
        }
        105 => {
            world.write_message(SessionAction::NewGame);
        }
        120 => {
            assert_eq!(world.resource::<MapSelection>().active, CityMap::Paris);
            assert_eq!(
                world
                    .resource::<Terrain>()
                    .river
                    .as_ref()
                    .unwrap()
                    .half_width,
                40.
            );
            assert_eq!(world.resource::<TunnelBudget>().total, 4);
            assert!(
                world
                    .query::<&StationQueue>()
                    .iter(world)
                    .all(|queue| queue.capacity == 4)
            );
            world.resource_mut::<PassengerDemand>().enabled = false;
            let station = world
                .query::<(Entity, &StationQueue)>()
                .iter(world)
                .next()
                .unwrap()
                .0;
            world
                .get_mut::<StationQueue>(station)
                .unwrap()
                .passengers
                .extend([Passenger::new(Shape::Square); 5]);
            world.resource_mut::<PassengerStats>().generated += 5;
            capture(world, "/tmp/mini-metro-paris.png");
        }
        300 => {
            assert!(
                world
                    .query::<&Overcrowding>()
                    .iter(world)
                    .any(|pressure| pressure.seconds > 8.)
            );
            let station = world
                .query::<(Entity, &Overcrowding)>()
                .iter(world)
                .find(|(_, p)| p.seconds > 8.)
                .unwrap()
                .0;
            let moving = world
                .query::<(&ChildOf, &Transform)>()
                .iter(world)
                .filter(|(parent, transform)| {
                    parent.parent() == station && transform.rotation != Quat::IDENTITY
                })
                .count();
            assert_eq!(
                moving, 5,
                "All five waiting symbols should fidget under pressure"
            );
            capture(world, "/tmp/mini-metro-paris-pressure.png");
        }
        310 => {
            let station = world
                .query::<(Entity, &Overcrowding)>()
                .iter(world)
                .find(|(_, pressure)| pressure.seconds > 8.)
                .unwrap()
                .0;
            world.resource_mut::<InterchangeStock>().total = 1;
            world.write_message(InstallInterchange(station));
        }
        320 => {
            assert!(
                world
                    .query::<&StationQueue>()
                    .iter(world)
                    .any(|queue| queue.capacity == 18 && queue.passengers.len() == 5)
            );
            let station = world
                .query::<(Entity, &StationQueue)>()
                .iter(world)
                .find(|(_, q)| q.capacity == 18)
                .unwrap()
                .0;
            assert!(
                world
                    .query::<(&ChildOf, &Transform)>()
                    .iter(world)
                    .filter(|(parent, _)| parent.parent() == station)
                    .all(|(_, transform)| transform.rotation == Quat::IDENTITY)
            );
        }
        350 => {
            println!(
                "Verified map selection/resume, city-specific menu text, Paris four-place platforms and four tunnels, five-person pressure, and eighteen-place integration"
            );
            world.write_message(AppExit::Success);
        }
        _ => {}
    }
}
fn capture(world: &mut World, path: &'static str) {
    let probes = if path.contains("menu") {
        let city = world.resource::<MapSelection>().selected;
        let (water, land) = if city == CityMap::Paris {
            (
                Vec2::new(680. - 600., 337.5 - 300.) * (800. / 675.),
                Vec2::new(620. - 600., 337.5 - 390.) * (800. / 675.),
            )
        } else {
            (Vec2::new(0., -18.), Vec2::new(0., 100.))
        };
        let scale = world
            .query::<(
                &mini_metro::presentation::interaction::UiButton,
                &GlobalTransform,
            )>()
            .iter(world)
            .find(|(button, _)| button.action == SessionAction::NextMap && button.size.x > 60.)
            .unwrap()
            .1
            .translation()
            .y
            / -10.;
        let appearance = *world.resource::<mini_metro::application::settings::Appearance>();
        let points = [
            (
                Vec2::new(330., 30.) + water * 0.17,
                appearance.color(mini_metro::presentation::palette::water(city).0),
            ),
            (Vec2::new(330., 30.) + land * 0.17, appearance.background()),
            (
                Vec2::new(252., -65.),
                mini_metro::presentation::palette::standard(city)[0],
            ),
        ];
        let mut cameras = world
            .query_filtered::<(&Camera, &GlobalTransform), With<mini_metro::presentation::scene::MapCamera>>(
            );
        let (camera, transform) = cameras.single(world).unwrap();
        let points = points.map(|(point, color)| {
            (
                camera
                    .world_to_viewport(transform, (point * scale).extend(46.))
                    .unwrap(),
                color,
            )
        });
        let dpi = world
            .query::<&Window>()
            .single(world)
            .unwrap()
            .scale_factor();
        points
            .into_iter()
            .map(|(point, color)| (point * dpi, color))
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let output = if std::env::args().any(|arg| arg == "--compact") {
        path.replace(".png", "-compact.png")
    } else {
        path.to_owned()
    };
    world
        .spawn(Screenshot::primary_window())
        .observe(move |event: On<ScreenshotCaptured>| {
            for (point, expected) in &probes {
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
                    "City thumbnail pixel differs at {point:?}: {actual:?} expected {expected:?}"
                );
            }
            event
                .image
                .clone()
                .try_into_dynamic()
                .unwrap()
                .save(artifacts::path(&output))
                .unwrap();
        });
}

fn navigate(world: &mut World, mut frame: Local<u32>) {
    *frame += 1;
    match *frame {
        70 => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::ArrowLeft),
        71 => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(KeyCode::ArrowLeft),
        73 => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::ArrowRight),
        74 => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(KeyCode::ArrowRight),
        78 | 80 => {
            let action = if *frame == 78 {
                SessionAction::PreviousMap
            } else {
                SessionAction::NextMap
            };
            let position = world
                .query::<(
                    &mini_metro::presentation::interaction::UiButton,
                    &GlobalTransform,
                )>()
                .iter(world)
                .find(|(button, _)| button.action == action && button.size.x < 60.)
                .unwrap()
                .1
                .translation();
            let mut cameras=world.query_filtered::<(&Camera,&GlobalTransform),With<mini_metro::presentation::scene::MapCamera>>();
            let (camera, transform) = cameras.single(world).unwrap();
            let screen = camera.world_to_viewport(transform, position).unwrap();
            world
                .query::<&mut Window>()
                .single_mut(world)
                .unwrap()
                .set_cursor_position(Some(screen));
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .press(MouseButton::Left);
        }
        79 | 81 => world
            .resource_mut::<ButtonInput<MouseButton>>()
            .release(MouseButton::Left),
        _ => {}
    }
}

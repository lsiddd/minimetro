//! Exercises map selection, resume, restart, and terrain rendering in a real window.
use crate::artifacts;
use crate::map_catalogue;
use crate::scenario;
use bevy::{
    app::AppExit,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
};
use mini_metro::presentation::appearance::{AppearancePalette, ThemeRole};
use mini_metro::{
    application::session::SessionAction,
    game::{
        interchanges::{InstallInterchange, InterchangeStock},
        maps::{CityMap, MapSelection},
        passengers::{Passenger, PassengerDemand, PassengerStats, StationQueue},
        state::Overcrowding,
        stations::Shape,
        terrain::{Terrain, TunnelBudget},
    },
};
pub fn scenario_main() {
    mini_metro::build_app()
        .add_plugins(scenario::SupportPlugin)
        .insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_secs_f64(0.05),
        ))
        .add_systems(
            PreUpdate,
            scenario
                .after(bevy::input::InputSystems)
                .run_if(scenario::ready),
        )
        .run();
}
fn scenario(world: &mut World) {
    world.resource_scope(|world, mut flow: Mut<scenario::Flow>| advance_scenario(world, &mut flow));
}

fn advance_scenario(world: &mut World, flow: &mut scenario::Flow) {
    scenario::focus(world);
    if crate::case_args().any(|arg| arg == "--catalogue") {
        map_catalogue::advance(world, flow);
        return;
    }
    let stage = flow.step(&[
        "resize viewport if requested",
        "select London",
        "capture city transition",
        "capture London menu",
        "start London",
        "verify London rules",
        "return to map menu",
        "press previous city key",
        "release previous city key",
        "verify procedural selection",
        "press next city key",
        "release next city key",
        "select Paris",
        "click previous city",
        "release previous city click",
        "click next city",
        "release next city click",
        "verify Paris selection",
        "resume London",
        "return from London",
        "capture Paris menu",
        "start Paris",
        "verify Paris rules and seed pressure",
        "capture fidgeting queue",
        "install interchange",
        "verify expanded queue",
        "finish",
    ]);

    if stage == "resize viewport if requested" && !crate::case_args().any(|a| a == "--compact") {
        flow.advance();
        return;
    }
    match stage {
        "resize viewport if requested" if crate::case_args().any(|arg| arg == "--compact") => {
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
        "select London" | "select Paris" => {
            world.write_message(SessionAction::NextMap);
        }
        "capture city transition" => capture(world, "/tmp/mini-metro-city-transition.png"),
        "capture London menu" => {
            await_equal!(
                flow,
                world.resource::<MapSelection>().selected,
                CityMap::London
            );
            capture(world, "/tmp/mini-metro-map-menu.png");
        }
        "start London" | "start Paris" => {
            world.write_message(SessionAction::NewGame);
        }
        "verify London rules" => {
            await_equal!(
                flow,
                world.resource::<MapSelection>().active,
                CityMap::London
            );
            await_equal!(
                flow,
                world
                    .resource::<Terrain>()
                    .river
                    .as_ref()
                    .unwrap()
                    .half_width,
                18.
            );
            await_equal!(flow, world.resource::<TunnelBudget>().total, 3);
            await_condition!(
                flow,
                world
                    .query::<&StationQueue>()
                    .iter(world)
                    .all(|queue| queue.capacity == 6)
            );
            world.resource_mut::<PassengerDemand>().enabled = false;
            capture(world, "/tmp/mini-metro-london.png");
        }
        "return to map menu" => {
            world.write_message(SessionAction::Menu);
        }
        "press previous city key" => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::ArrowLeft),
        "release previous city key" => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(KeyCode::ArrowLeft),
        "verify procedural selection" => {
            await_equal!(
                flow,
                world.resource::<MapSelection>().selected,
                CityMap::Procedural
            );
            await_equal!(
                flow,
                world.resource::<MapSelection>().active,
                CityMap::London
            );
        }
        "press next city key" => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::ArrowRight),
        "release next city key" => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(KeyCode::ArrowRight),
        "click previous city" | "click next city" => {
            let action = if stage == "click previous city" {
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
        "release previous city click" | "release next city click" => world
            .resource_mut::<ButtonInput<MouseButton>>()
            .release(MouseButton::Left),
        "verify Paris selection" => {
            await_equal!(
                flow,
                world.resource::<MapSelection>().selected,
                CityMap::Paris
            );
            await_equal!(
                flow,
                world.resource::<MapSelection>().active,
                CityMap::London
            );
        }
        "resume London" => {
            world.write_message(SessionAction::Resume);
        }
        "return from London" => {
            await_equal!(
                flow,
                world.resource::<MapSelection>().active,
                CityMap::London
            );
            world.write_message(SessionAction::Menu);
        }
        "capture Paris menu" => {
            await_condition!(
                flow,
                world
                    .query::<&Text2d>()
                    .iter(world)
                    .any(|text| text.0 == CityMap::Paris.rules().description())
            );
            capture(world, "/tmp/mini-metro-paris-menu.png");
        }
        "verify Paris rules and seed pressure" => {
            await_equal!(
                flow,
                world.resource::<MapSelection>().active,
                CityMap::Paris
            );
            await_equal!(
                flow,
                world
                    .resource::<Terrain>()
                    .river
                    .as_ref()
                    .unwrap()
                    .half_width,
                40.
            );
            await_equal!(flow, world.resource::<TunnelBudget>().total, 4);
            await_condition!(
                flow,
                world
                    .query::<&StationQueue>()
                    .iter(world)
                    .all(|queue| queue.capacity == 4)
            );
            world.resource_mut::<PassengerDemand>().enabled = false;
            // Seed the complete queue rather than depending on random births before
            // demand was disabled. This stage must always contain exactly five.
            for mut queue in world.query::<&mut StationQueue>().iter_mut(world) {
                queue.passengers.clear();
            }
            world.resource_mut::<PassengerStats>().generated = 0;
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
        "capture fidgeting queue" => {
            await_condition!(
                flow,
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
            await_equal!(
                flow,
                moving,
                5,
                "All five waiting symbols should fidget under pressure"
            );
            capture(world, "/tmp/mini-metro-paris-pressure.png");
        }
        "install interchange" => {
            let station = world
                .query::<(Entity, &Overcrowding)>()
                .iter(world)
                .find(|(_, pressure)| pressure.seconds > 8.)
                .unwrap()
                .0;
            world.resource_mut::<InterchangeStock>().total = 1;
            world.write_message(InstallInterchange(station));
        }
        "verify expanded queue" => {
            await_condition!(
                flow,
                world
                    .query::<&StationQueue>()
                    .iter(world)
                    .any(|queue| queue.capacity == 12 && queue.passengers.len() == 5)
            );
            let station = world
                .query::<(Entity, &StationQueue)>()
                .iter(world)
                .find(|(_, q)| q.capacity == 12)
                .unwrap()
                .0;
            await_condition!(
                flow,
                world
                    .query::<(&ChildOf, &Transform)>()
                    .iter(world)
                    .filter(|(parent, _)| parent.parent() == station)
                    .all(|(_, transform)| transform.rotation == Quat::IDENTITY)
            );
        }
        "finish" => {
            println!(
                "Verified map selection/resume, city-specific menu text, Paris four-place platforms and four tunnels, five-person pressure, and twelve-place Paris integration"
            );
            world.write_message(AppExit::Success);
        }
        _ => return,
    }
    flow.advance();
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
                ThemeRole::Water.color(appearance.night, city),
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
    let output = if crate::case_args().any(|arg| arg == "--compact") {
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

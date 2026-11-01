//! Native day/night pixels, keyboard/button interaction, new scene assets and preference persistence.
use crate::artifacts;
use crate::scenario;
use bevy::{
    app::AppExit,
    input::InputSystems,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
    time::TimeUpdateStrategy,
};
use mini_metro::presentation::appearance::AppearancePalette;
use mini_metro::{
    application::{
        session::SessionAction,
        settings::{Appearance, AudioSettings},
    },
    game::{
        maps::{CityMap, MapSelection},
        network::Network,
        passengers::{Onboard, Passenger, PassengerDemand, PassengerStats, StationQueue},
        state::{GameState, SessionStatus},
        stations::{Shape, Station},
        terrain::Terrain,
    },
    presentation::{interaction::UiButton, layout::palette_position, scene::MapCamera},
};
#[derive(Resource, Default)]
struct Scenario {
    captures: usize,
    audit_initial_session: bool,
}
pub fn scenario_main() {
    mini_metro::build_app()
        .add_plugins(scenario::SupportPlugin)
        .insert_state(GameState::Playing)
        .insert_resource(SessionStatus { started: true })
        .insert_resource(AudioSettings {
            enabled: false,
            ..default()
        })
        .insert_resource(TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_secs_f64(0.05),
        ))
        .init_resource::<Scenario>()
        .add_systems(PreUpdate, drive.after(InputSystems).run_if(scenario::ready))
        .run();
}
fn click_theme(world: &mut World) {
    let point = world
        .query::<(&UiButton, &GlobalTransform)>()
        .iter(world)
        .find(|(button, _)| button.action == SessionAction::ToggleNight)
        .unwrap()
        .1
        .translation();
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
    let (camera, global) = cameras.single(world).unwrap();
    let cursor = camera.world_to_viewport(global, point).unwrap();
    let mut windows = world.query::<&mut Window>();
    let mut window = windows.single_mut(world).unwrap();
    let window = window.bypass_change_detection();
    window.focused = true;
    window.set_cursor_position(Some(cursor));
    world
        .resource_mut::<ButtonInput<MouseButton>>()
        .press(MouseButton::Left);
}
fn paris_point(x: f32, y: f32) -> Vec2 {
    Vec2::new(x - 600., 337.5 - y) * (800. / 675.)
}
fn capture(world: &mut World, output: &'static str, map: bool, stroke: bool) {
    let appearance = *world.resource::<Appearance>();
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
    let (camera, global) = cameras.single(world).unwrap();
    let mut probes = vec![(Vec2::new(2., 2.), appearance.background())];
    if map {
        for (point, color) in [
            (
                paris_point(680., 300.),
                appearance.color(mini_metro::presentation::palette::water(CityMap::Paris).0),
            ),
            (paris_point(620., 390.), appearance.background()),
            (
                palette_position(0, 3),
                mini_metro::presentation::palette::standard(CityMap::Paris)[0],
            ),
        ] {
            probes.push((
                camera.world_to_viewport(global, point.extend(0.)).unwrap(),
                color,
            ));
        }
        if stroke {
            probes.push((
                camera
                    .world_to_viewport(
                        global,
                        (paris_point(670., 510.) + Vec2::new(12.5, 0.)).extend(3.),
                    )
                    .unwrap(),
                appearance.color(Color::srgb(0.19, 0.21, 0.23)),
            ));
        }
    }
    let mut windows = world.query::<&Window>();
    let scale = windows.single(world).unwrap().scale_factor();
    world.spawn(Screenshot::primary_window()).observe(
        move |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
            for (point, color) in &probes {
                let point = *point * scale;
                let actual = event
                    .image
                    .get_color_at(point.x as u32, point.y as u32)
                    .unwrap()
                    .to_srgba();
                let expected = color.to_srgba();
                assert!(
                    (actual.red - expected.red).abs()
                        + (actual.green - expected.green).abs()
                        + (actual.blue - expected.blue).abs()
                        < 0.25,
                    "Wrong theme pixel: {actual:?} vs {expected:?}"
                );
            }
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
    world.resource_scope(|world, mut flow: Mut<scenario::Flow>| advance_scenario(world, &mut flow));
}

fn advance_scenario(world: &mut World, flow: &mut scenario::Flow) {
    scenario::focus(world);
    let stage = flow.step(&[
        "configure city",
        "press KeyN",
        "release KeyN",
        "capture night",
        "apply Menu",
        "apply fixture change",
        "release Left",
        "capture day menu",
        "apply Resume",
        "capture day restored",
        "press KeyN (2)",
        "release KeyN (2)",
        "apply NewGame",
        "capture night restart",
        "verify state",
    ]);

    if world.resource::<Scenario>().audit_initial_session {
        let waiting: usize = world
            .query::<&StationQueue>()
            .iter(world)
            .map(|queue| queue.passengers.len())
            .sum();
        let riding: usize = world
            .query::<&Onboard>()
            .iter(world)
            .map(|onboard| onboard.passengers.len())
            .sum();
        assert_eq!(
            world.resource::<PassengerStats>().delivered + (waiting + riding) as u64,
            3
        );
    }
    match stage {
        "configure city" => {
            let old = world
                .query_filtered::<Entity, With<Station>>()
                .iter(world)
                .collect::<Vec<_>>();
            for entity in old {
                world.despawn(entity);
            }
            *world.resource_mut::<Terrain>() = CityMap::Paris.terrain();
            *world.resource_mut::<MapSelection>() = MapSelection {
                selected: CityMap::Paris,
                active: CityMap::Paris,
            };
            world.resource_mut::<PassengerDemand>().enabled = false;
            let ids = [
                (Shape::Circle, paris_point(670., 220.)),
                (Shape::Triangle, paris_point(670., 390.)),
                (Shape::Square, paris_point(670., 510.)),
            ]
            .map(|(shape, position)| {
                world
                    .spawn((Station { shape, position }, CityMap::Paris.rules().queue()))
                    .id()
            });
            world.resource_mut::<Network>().lines[0].stops = ids.to_vec();
            world
                .get_mut::<StationQueue>(ids[0])
                .unwrap()
                .passengers
                .extend([Passenger::new(Shape::Square); 3]);
            world.resource_mut::<PassengerStats>().generated = 3;
            world.resource_mut::<Scenario>().audit_initial_session = true;
        }
        "press KeyN" | "press KeyN (2)" => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyN),
        "release KeyN" | "release KeyN (2)" => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(KeyCode::KeyN),
        "capture night" => {
            await_condition!(flow, scenario::stations_revealed(world));
            await_condition!(flow, world.resource::<Appearance>().night);
            capture(world, "/tmp/mini-metro-night.png", true, true);
        }
        "apply Menu" => {
            world.write_message(SessionAction::Menu);
        }
        "apply fixture change" => click_theme(world),
        "release Left" => world
            .resource_mut::<ButtonInput<MouseButton>>()
            .release(MouseButton::Left),
        "capture day menu" => {
            await_condition!(flow, !world.resource::<Appearance>().night);
            capture(world, "/tmp/mini-metro-day-menu.png", false, false);
        }
        "apply Resume" => {
            world.write_message(SessionAction::Resume);
        }
        "capture day restored" => capture(world, "/tmp/mini-metro-day-restored.png", true, true),
        "apply NewGame" => {
            await_condition!(flow, world.resource::<Appearance>().night);
            world.resource_mut::<Scenario>().audit_initial_session = false;
            world.write_message(SessionAction::NewGame);
        }
        "capture night restart" => {
            await_condition!(flow, world.resource::<Appearance>().night);
            capture(world, "/tmp/mini-metro-night-restart.png", true, false);
        }
        "verify state" => {
            await_equal!(flow, world.resource::<Scenario>().captures, 4);
            println!(
                "Verified day/night background, water, island, station and line pixels, real button/N input, conservation and preference across restart"
            );
            world.write_message(AppExit::Success);
        }
        _ => return,
    }
    flow.advance();
}

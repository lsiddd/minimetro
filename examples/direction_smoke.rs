//! Pixel verification of pause-only direction markers on curved and reverse occupied legs.
#[path = "support/artifacts.rs"]
mod artifacts;
#[macro_use]
#[path = "support/scenario.rs"]
mod scenario;
use bevy::{
    app::AppExit,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
    time::TimeUpdateStrategy,
};
use mini_metro::{
    application::{session::SessionAction, settings::AudioSettings},
    game::{
        network::{LINE_COLORS, Network},
        passengers::PassengerDemand,
        simulation::{RailLeg, Train},
        state::{GameClock, GameState, SessionStatus},
        stations::{Shape, Station},
        terrain::Terrain,
        tracks::path_for,
    },
    presentation::scene::MapCamera,
};
#[derive(Resource, Default)]
struct Scenario {
    trains: Vec<Entity>,
    frozen: Vec<(f32, Vec3)>,
    clock: f32,
    captures: usize,
}
fn main() {
    mini_metro::build_app()
        .add_plugins(scenario::SupportPlugin)
        .insert_state(GameState::Paused)
        .insert_resource(SessionStatus { started: true })
        .insert_resource(AudioSettings {
            enabled: false,
            ..default()
        })
        .insert_resource(TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_secs_f64(0.05),
        ))
        .init_resource::<Scenario>()
        .add_systems(
            Update,
            drive
                .after(mini_metro::application::session::SessionActionsSet)
                .run_if(scenario::ready),
        )
        .run();
}
fn capture(world: &mut World, visible: bool, output: &'static str) {
    let entities = world.resource::<Scenario>().trains.clone();
    let probes = entities
        .iter()
        .flat_map(|entity| {
            let train = world.get::<Train>(*entity).unwrap();
            let transform = world.get::<Transform>(*entity).unwrap();
            let forward = transform.rotation * Vec3::X;
            let side = transform.rotation * Vec3::Y;
            let centre = transform.translation + side * 18.;
            // The triangle narrows toward +X: one interior tip pixel and one outside the pointed end.
            [
                (
                    centre + forward * 2.,
                    visible.then_some(LINE_COLORS[train.line]),
                ),
                (centre + forward * 2. + side * 4., None),
            ]
        })
        .collect::<Vec<_>>();
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
    let (camera, global) = cameras.single(world).unwrap();
    let probes = probes
        .into_iter()
        .map(|(point, color)| (camera.world_to_viewport(global, point).unwrap(), color))
        .collect::<Vec<_>>();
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
                let expected = color
                    .unwrap_or(mini_metro::presentation::config::BACKGROUND)
                    .to_srgba();
                assert!(
                    (actual.red - expected.red).abs()
                        + (actual.green - expected.green).abs()
                        + (actual.blue - expected.blue).abs()
                        < 0.25,
                    "Wrong direction marker pixel: {actual:?}, expected {expected:?}"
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
        "capture directions paused",
        "apply Resume",
        "capture directions running",
        "apply Pause",
        "capture directions repaused",
        "verify state",
    ]);

    match stage {
        "configure city" => {
            let old = world
                .query_filtered::<Entity, With<Station>>()
                .iter(world)
                .collect::<Vec<_>>();
            for entity in old {
                world.despawn(entity);
            }
            *world.resource_mut::<Terrain>() = Terrain { river: None };
            world.resource_mut::<PassengerDemand>().enabled = false;
            let a = world
                .spawn(Station {
                    shape: Shape::Circle,
                    position: Vec2::new(-280., -100.),
                })
                .id();
            let b = world
                .spawn(Station {
                    shape: Shape::Square,
                    position: Vec2::new(280., 100.),
                })
                .id();
            world.resource_mut::<Network>().lines[0].stops = vec![a, b];
            let mut entities = Vec::new();
            for (from, to, direction, distance) in [(a, b, 1, 278.), (b, a, -1, 120.)] {
                let path = path_for(world.resource::<Network>(), 0, from, to, |entity| {
                    world.get::<Station>(entity).map(|station| station.position)
                })
                .unwrap();
                let (point, angle) = path.sample(distance);
                entities.push(
                    world
                        .spawn((
                            Train {
                                line: 0,
                                distance,
                                direction,
                                dwell: 0.,
                            },
                            RailLeg { from, to, path },
                            Transform::from_translation(point.extend(4.))
                                .with_rotation(Quat::from_rotation_z(angle)),
                            Visibility::default(),
                        ))
                        .id(),
                );
            }
            world.resource_mut::<Scenario>().trains = entities;
        }
        "capture directions paused" => {
            let entities = world.resource::<Scenario>().trains.clone();
            world.resource_mut::<Scenario>().frozen = entities
                .iter()
                .map(|entity| {
                    (
                        world.get::<Train>(*entity).unwrap().distance,
                        world.get::<Transform>(*entity).unwrap().translation,
                    )
                })
                .collect();
            world.resource_mut::<Scenario>().clock = world.resource::<GameClock>().elapsed;
            capture(world, true, "/tmp/mini-metro-directions-paused.png");
        }
        "apply Resume" => {
            let scenario = world.resource::<Scenario>();
            assert_eq!(world.resource::<GameClock>().elapsed, scenario.clock);
            for (entity, (distance, point)) in scenario.trains.iter().zip(&scenario.frozen) {
                assert_eq!(world.get::<Train>(*entity).unwrap().distance, *distance);
                assert_eq!(world.get::<Transform>(*entity).unwrap().translation, *point);
            }
            if !flow.observe_for(
                world.resource::<Time<Real>>().delta(),
                std::time::Duration::from_secs(1),
            ) {
                return;
            }
            world.write_message(SessionAction::Resume);
        }
        "capture directions running" => {
            await_equal!(
                flow,
                *world.resource::<State<GameState>>().get(),
                GameState::Playing
            );
            await_condition!(
                flow,
                world.resource::<GameClock>().elapsed > world.resource::<Scenario>().clock
            );
            capture(world, false, "/tmp/mini-metro-directions-running.png")
        }
        "apply Pause" => {
            world.write_message(SessionAction::Pause);
        }
        "capture directions repaused" => {
            await_equal!(
                flow,
                *world.resource::<State<GameState>>().get(),
                GameState::Paused
            );
            capture(world, true, "/tmp/mini-metro-directions-repaused.png")
        }
        "verify state" => {
            await_equal!(flow, world.resource::<Scenario>().captures, 3);
            println!(
                "Verified paused direction pixels on a curve and a reverse leg, frozen train poses/clock, hide on resume and reveal on pause"
            );
            world.write_message(AppExit::Success);
        }
        _ => return,
    }
    flow.advance();
}

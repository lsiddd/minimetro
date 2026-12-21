//! Passenger forecasts account for an actual four-carriage consist blocking departure.
use crate::artifacts;
use crate::scenario;
use bevy::{
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
    time::TimeUpdateStrategy,
};
use mini_metro::{
    application::{session::SessionAction, settings::AudioSettings},
    game::{
        fleet::{Fleet, RollingStock, TrainTrail},
        network::Network,
        passengers::{
            DEPARTURE_DELAY_SECONDS, Onboard, PASSENGER_SERVICE_SECONDS, Passenger,
            PassengerDemand, PassengerStats, StationQueue, TRAIN_CAPACITY,
        },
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
    follower: Option<Entity>,
    alternative: Option<Entity>,
    frozen: (f64, f32),
    captures: usize,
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
        .add_systems(
            Update,
            drive
                .after(mini_metro::application::session::SessionActionsSet)
                .run_if(scenario::ready),
        )
        .run();
}
fn capture(world: &mut World) {
    let entity = world.resource::<Scenario>().alternative.unwrap();
    let position = world.get::<Transform>(entity).unwrap().translation;
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
    let (camera, global) = cameras.single(world).unwrap();
    let point = camera.world_to_viewport(global, position).unwrap();
    let mut windows = world.query::<&Window>();
    let point = point * windows.single(world).unwrap().scale_factor();
    world.spawn(Screenshot::primary_window()).observe(
        move |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
            let mut dark = 0;
            for y in point.y as u32 - 12..=point.y as u32 + 12 {
                for x in point.x as u32 - 18..=point.x as u32 + 18 {
                    let color = event.image.get_color_at(x, y).unwrap().to_srgba();
                    if (color.red < 0.4 && color.green < 0.4 && color.blue < 0.4)
                        || color.red.max(color.green).max(color.blue)
                            - color.red.min(color.green).min(color.blue)
                            > 0.35
                    {
                        dark += 1;
                    }
                }
            }
            assert!(dark > 10, "Alternative train did not render");
            artifacts::save(&event.image, "mini-metro-convoy-journey.png");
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
        "verify passengers",
        "capture scene",
        "apply Pause",
        "record frozen state",
        "verify state",
        "apply Resume",
        "verify deliveries",
    ]);

    if stage != "configure city" {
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
            36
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
            *world.resource_mut::<Terrain>() = Terrain { river: None };
            world.resource_mut::<PassengerDemand>().enabled = false;
            world.resource_mut::<Fleet>().carriages = 4;
            let ids = [
                (Shape::Circle, Vec2::new(-130., -70.)),
                (Shape::Triangle, Vec2::new(0., -70.)),
                (Shape::Square, Vec2::new(130., -70.)),
            ]
            .map(|(shape, position)| world.spawn(Station { shape, position }).id());
            for line in 0..2 {
                world.resource_mut::<Network>().lines[line].stops = ids.to_vec();
            }
            let path = |world: &World, line, from, to| {
                path_for(world.resource::<Network>(), line, from, to, |entity| {
                    world.get::<Station>(entity).map(|station| station.position)
                })
                .unwrap()
            };
            let past = path(world, 0, ids[0], ids[1]);
            let mut trail = TrainTrail::default();
            for step in 0..=40 {
                let (p, a) = past.sample(past.length() * step as f32 / 40.);
                trail.record(if step == 0 { 0. } else { past.length() / 40. }, p, a);
            }
            let next = path(world, 0, ids[1], ids[2]);
            let (p, a) = next.sample(0.);
            // Two full cars unload while the alternative boards one car at the origin.
            let unloading = 2 * TRAIN_CAPACITY;
            let mut passengers = vec![Passenger::new(Shape::Triangle); unloading];
            passengers.extend([Passenger::new(Shape::Square); 3 * TRAIN_CAPACITY]);
            world.spawn((
                Train {
                    track_revision: 0,
                    line: 0,
                    distance: 0.,
                    direction: 1,
                    dwell: unloading as f32 * PASSENGER_SERVICE_SECONDS + DEPARTURE_DELAY_SECONDS,
                },
                RailLeg {
                    from: ids[1],
                    to: ids[2],
                    path: next,
                },
                RollingStock { carriages: 4 },
                Onboard {
                    capacity: passengers.len(),
                    passengers,
                },
                trail,
                Transform::from_translation(p.extend(4.)).with_rotation(Quat::from_rotation_z(a)),
                Visibility::default(),
            ));
            let mut vehicles = Vec::new();
            for (line, dwell) in [(0, 0.), (1, 0.3)] {
                let next = path(world, line, ids[0], ids[1]);
                let (p, a) = next.sample(0.);
                vehicles.push(
                    world
                        .spawn((
                            Train {
                                track_revision: 0,
                                line,
                                distance: 0.,
                                direction: 1,
                                dwell,
                            },
                            RailLeg {
                                from: ids[0],
                                to: ids[1],
                                path: next,
                            },
                            Transform::from_translation(p.extend(4.))
                                .with_rotation(Quat::from_rotation_z(a)),
                            Visibility::default(),
                        ))
                        .id(),
                );
            }
            world.resource_mut::<Scenario>().follower = Some(vehicles[0]);
            world.resource_mut::<Scenario>().alternative = Some(vehicles[1]);
            world
                .get_mut::<StationQueue>(ids[0])
                .unwrap()
                .passengers
                .extend([Passenger::new(Shape::Square); 6]);
            world.resource_mut::<PassengerStats>().generated = 36;
        }
        "verify passengers" => {
            let follower = world.resource::<Scenario>().follower.unwrap();
            let alternative = world.resource::<Scenario>().alternative.unwrap();
            await_condition!(flow, world.get::<Train>(follower).unwrap().distance < 0.001);
            await_condition!(
                flow,
                world
                    .get::<Onboard>(follower)
                    .unwrap()
                    .passengers
                    .is_empty()
            );
            await_equal!(
                flow,
                world.get::<Onboard>(alternative).unwrap().passengers.len(),
                6
            );
        }
        "capture scene" => capture(world),
        "apply Pause" => {
            world.write_message(SessionAction::Pause);
        }
        "record frozen state" => {
            await_equal!(
                flow,
                *world.resource::<State<GameState>>().get(),
                GameState::Paused
            );
            let entity = world.resource::<Scenario>().follower.unwrap();
            world.resource_mut::<Scenario>().frozen = (
                world.resource::<GameClock>().elapsed,
                world.get::<Train>(entity).unwrap().distance,
            );
        }
        "verify state" => {
            let entity = world.resource::<Scenario>().follower.unwrap();
            assert_eq!(
                (
                    world.resource::<GameClock>().elapsed,
                    world.get::<Train>(entity).unwrap().distance
                ),
                world.resource::<Scenario>().frozen
            );
            if !flow.observe_for(
                world.resource::<Time<Real>>().delta(),
                std::time::Duration::from_secs(1),
            ) {
                return;
            }
        }
        "apply Resume" => {
            world.write_message(SessionAction::Resume);
            let tick = world.resource::<Time<Fixed>>().timestep();
            world.insert_resource(TimeUpdateStrategy::ManualDuration(tick * 10));
        }
        "verify deliveries" => {
            await_equal!(flow, world.resource::<PassengerStats>().delivered, 36);
            await_equal!(flow, world.resource::<Scenario>().captures, 1);
            flow.finish();
        }
        _ => return,
    }
    flow.advance();
}

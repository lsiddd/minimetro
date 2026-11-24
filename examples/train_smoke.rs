//! Runs the actual fixed-step simulation and validates a rendered train.
use crate::artifacts;
use crate::scenario;
use bevy::{
    app::AppExit,
    ecs::system::SystemParam,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
    time::TimeUpdateStrategy,
};
use mini_metro::{
    game::{
        network::Network,
        simulation::{RailLeg, TRAIN_SPEED, Train, TrainMotion},
        stations::{CityGenerator, Station},
    },
    presentation::scene::MapCamera,
};
use std::time::Duration;

#[derive(Resource, Default)]
struct Check {
    previous_distance: f32,
    started: f64,
}

#[derive(SystemParam)]
struct View<'w, 's> {
    window: Single<'w, 's, &'static Window>,
    camera: Single<'w, 's, (&'static Camera, &'static GlobalTransform), With<MapCamera>>,
}

pub fn scenario_main() {
    mini_metro::build_app()
        .add_plugins(scenario::SupportPlugin)
        .insert_state(mini_metro::game::state::GameState::Playing)
        .insert_resource(CityGenerator::seeded(42))
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1.0 / 60.0,
        )))
        .init_resource::<Check>()
        .add_systems(Update, check_simulation.run_if(scenario::ready))
        .run();
}

fn check_simulation(
    measurements: (
        ResMut<Check>,
        ResMut<scenario::Flow>,
        Res<mini_metro::game::state::GameClock>,
    ),
    mut network: ResMut<Network>,
    stations: Query<Entity, With<Station>>,
    trains: Query<(&Train, &RailLeg, &Transform, &TrainMotion)>,
    view: View,
    mut commands: Commands,
) {
    let (mut check, mut flow, clock) = measurements;
    let View { camera, window } = view;
    match flow.step(&[
        "build route",
        "record moving train",
        "measure cruising speed",
    ]) {
        "build route" => {
            let mut ids: Vec<_> = stations.iter().collect();
            ids.sort_by_key(|e| e.to_bits());
            await_equal!(flow, ids.len(), 3);
            network.lines[0].stops = ids;
        }
        "record moving train" => {
            let Ok((train, leg, _, motion)) = trains.single() else {
                return;
            };
            await_condition!(
                flow,
                train.dwell == 0.0
                    && motion.speed == TRAIN_SPEED
                    && train.distance > 5.0
                    && train.distance
                        + TRAIN_SPEED * 0.4
                        + mini_metro::game::motion::braking_distance(TRAIN_SPEED)
                        < leg.path.length()
            );
            check.previous_distance = train.distance;
            check.started = clock.elapsed;
        }
        "measure cruising speed" => {
            await_condition!(flow, clock.elapsed - check.started >= 0.25);
            let (train, leg, transform, _) = trains.single().unwrap();
            let elapsed = clock.elapsed - check.started;
            assert!(
                (train.distance - check.previous_distance - TRAIN_SPEED * elapsed as f32).abs()
                    < 0.02
            );
            assert!(
                leg.path
                    .sample(train.distance)
                    .0
                    .distance(transform.translation.truncate())
                    < 0.001
            );
            let (camera, global) = *camera;
            let center = camera
                .world_to_viewport(global, transform.translation)
                .unwrap()
                * window.scale_factor();
            commands.spawn(Screenshot::primary_window()).observe(
                move |capture: On<ScreenshotCaptured>, mut exit: MessageWriter<AppExit>| {
                    let image = &capture.image;
                    artifacts::save(image, "mini-metro-train.png");
                    let mut dark = 0;
                    for y in (center.y as u32).saturating_sub(14)
                        ..=(center.y as u32 + 14).min(image.height() - 1)
                    {
                        for x in (center.x as u32).saturating_sub(20)
                            ..=(center.x as u32 + 20).min(image.width() - 1)
                        {
                            let c = image.get_color_at(x, y).unwrap().to_srgba();
                            if (c.red < 0.3 && c.green < 0.3 && c.blue < 0.3)
                                || c.red.max(c.green).max(c.blue) - c.red.min(c.green).min(c.blue)
                                    > 0.35
                            {
                                dark += 1;
                            }
                        }
                    }
                    assert!(
                        dark > 10,
                        "Train should be visible at its simulated position"
                    );
                    exit.write(AppExit::Success);
                },
            );
        }
        _ => return,
    }
    flow.advance();
}

//! Runs the actual fixed-step simulation and validates a rendered train.
#[path = "support/artifacts.rs"]
mod artifacts;
use bevy::{
    app::AppExit,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
    time::TimeUpdateStrategy,
};
use mini_metro::{
    game::{
        network::Network,
        simulation::{RailLeg, TRAIN_SPEED, Train},
        stations::{CityGenerator, Station},
    },
    presentation::scene::MapCamera,
};
use std::time::Duration;

#[derive(Resource, Default)]
struct Check {
    frame: u32,
    previous_distance: f32,
}

fn main() {
    mini_metro::build_app()
        .insert_state(mini_metro::game::state::GameState::Playing)
        .insert_resource(CityGenerator::seeded(42))
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1.0 / 60.0,
        )))
        .init_resource::<Check>()
        .add_systems(Update, check_simulation)
        .run();
}

fn check_simulation(
    mut check: ResMut<Check>,
    mut network: ResMut<Network>,
    stations: Query<Entity, With<Station>>,
    trains: Query<(&Train, &RailLeg, &Transform)>,
    camera: Single<(&Camera, &GlobalTransform), With<MapCamera>>,
    window: Single<&Window>,
    mut commands: Commands,
) {
    check.frame += 1;
    if check.frame == 5 {
        let mut ids: Vec<_> = stations.iter().collect();
        ids.sort_by_key(|e| e.to_bits());
        assert_eq!(ids.len(), 3);
        network.lines[0].stops = ids;
    }
    if check.frame == 70 {
        check.previous_distance = trains.single().unwrap().0.distance;
    }
    if check.frame == 130 {
        let (train, leg, transform) = trains.single().unwrap();
        assert!((train.distance - check.previous_distance - TRAIN_SPEED).abs() < 0.01);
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
        commands.spawn(Screenshot::primary_window())
            .observe(move |capture: On<ScreenshotCaptured>, mut exit: MessageWriter<AppExit>| {
                // The rendered train's dark body extends beyond the colored rail.
                let image=&capture.image;
                image.clone().try_into_dynamic().unwrap().save(artifacts::path("/tmp/mini-metro-stage3.png")).unwrap();
                let mut dark=0;
                for y in (center.y as u32).saturating_sub(14)..=(center.y as u32+14).min(image.height()-1) {
                    for x in (center.x as u32).saturating_sub(20)..=(center.x as u32+20).min(image.width()-1) {
                        let c=image.get_color_at(x,y).unwrap().to_srgba();
                        if c.red<0.3 && c.green<0.3 && c.blue<0.3 { dark+=1; }
                    }
                }
                assert!(dark>10,"Train should be visible at its simulated position");
                println!("Verified 65 world units per second and a visible train on the sampled track ({dark} dark pixels)");
                exit.write(AppExit::Success);
            });
    }
    assert!(check.frame < 3000, "Train smoke test timed out");
}

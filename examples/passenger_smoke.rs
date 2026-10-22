//! End-to-end capacity, rendered queue and two-line transfer scenario.
#[path = "support/artifacts.rs"]
mod artifacts;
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
        passengers::{Onboard, Passenger, PassengerDemand, PassengerStats, StationQueue},
        stations::{CityGenerator, Shape, Station},
    },
    presentation::scene::MapCamera,
};
use std::time::Duration;

#[derive(Resource, Default)]
struct Scenario {
    frame: u32,
    origin: Option<Entity>,
    image_verified: bool,
}

#[derive(SystemParam)]
struct Scene<'w, 's> {
    network: ResMut<'w, Network>,
    stations: Query<'w, 's, (Entity, &'static Station, &'static mut StationQueue)>,
    trains: Query<'w, 's, &'static Onboard>,
    stats: ResMut<'w, PassengerStats>,
    camera: Single<'w, 's, (&'static Camera, &'static GlobalTransform), With<MapCamera>>,
    window: Single<'w, 's, &'static Window>,
}
fn main() {
    let mut demand = PassengerDemand::seeded(42);
    demand.enabled = false;
    mini_metro::build_app()
        .insert_state(mini_metro::game::state::GameState::Playing)
        .insert_resource(CityGenerator::seeded(42))
        .insert_resource(demand)
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1.0 / 60.0,
        )))
        .init_resource::<Scenario>()
        .add_systems(Update, run_scenario)
        .run();
}
fn run_scenario(
    mut scenario: ResMut<Scenario>,
    mut scene: Scene,
    mut commands: Commands,
    mut exit: MessageWriter<AppExit>,
) {
    scenario.frame += 1;
    if scenario.frame == 5 {
        let id = |shape| {
            scene
                .stations
                .iter()
                .find(|(_, s, _)| s.shape == shape)
                .unwrap()
                .0
        };
        let origin = id(Shape::Circle);
        let transfer = id(Shape::Triangle);
        let destination = id(Shape::Square);
        scenario.origin = Some(origin);
        scene.network.lines[0].stops = vec![origin, transfer];
        scene.network.lines[1].stops = vec![transfer, destination];
        scene
            .stations
            .get_mut(origin)
            .unwrap()
            .2
            .passengers
            .extend([Passenger::new(Shape::Square); 8]);
        scene.stats.generated = 8;
    }
    if scenario.frame == 180 {
        assert_eq!(
            scene
                .trains
                .iter()
                .map(|t| t.passengers.len())
                .sum::<usize>(),
            6
        );
        let (_, station, queue) = scene.stations.get(scenario.origin.unwrap()).unwrap();
        assert_eq!(queue.passengers.len(), 2);
        let (camera, transform) = *scene.camera;
        let center = camera
            .world_to_viewport(
                transform,
                (station.position + Vec2::new(24.0, 8.0)).extend(5.3),
            )
            .unwrap()
            * scene.window.scale_factor();
        commands.spawn(Screenshot::primary_window()).observe(
            move |capture: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
                let image = &capture.image;
                image
                    .clone()
                    .try_into_dynamic()
                    .unwrap()
                    .save(artifacts::path("/tmp/mini-metro-stage4.png"))
                    .unwrap();
                let color = image
                    .get_color_at(center.x as u32, center.y as u32)
                    .unwrap()
                    .to_srgba();
                assert!(
                    color.red < 0.35 && color.green < 0.35 && color.blue < 0.35,
                    "Expected a rendered passenger symbol beside the origin station"
                );
                scenario.image_verified = true;
            },
        );
    }
    if scenario.frame > 180 && scene.stats.delivered == 8 && scenario.image_verified {
        assert!(scene.trains.iter().all(|t| t.passengers.is_empty()));
        assert!(
            scene
                .stations
                .iter()
                .all(|(_, _, q)| q.passengers.is_empty())
        );
        println!(
            "Verified rendered passenger queue, six-seat limit and all eight deliveries via a transfer; zero lost passengers"
        );
        exit.write(AppExit::Success);
    }
    assert!(
        scenario.frame < 3600,
        "Passenger transfer scenario did not complete"
    );
}

//! Native daily-history result rendering, including night palette and session reset.
#[path = "support/artifacts.rs"]
mod artifacts;
use bevy::{
    app::AppExit,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
};
use mini_metro::{
    application::{session::SessionAction, settings::Appearance},
    game::{
        passengers::{Passenger, PassengerDemand, PassengerStats, StationQueue},
        state::{DAY_SECONDS, GameClock, GameResult, GameState, SessionStatus},
        stations::Shape,
        statistics::SessionHistory,
    },
};
#[derive(Resource, Default)]
struct Scenario {
    frame: usize,
    captures: usize,
    frozen_clock: f32,
}
fn main() {
    mini_metro::build_app()
        .insert_state(GameState::Playing)
        .insert_resource(SessionStatus { started: true })
        .insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_millis(20),
        ))
        .init_resource::<Scenario>()
        .add_systems(PreUpdate, drive.after(bevy::input::InputSystems))
        .run();
}
fn capture(world: &mut World, night: bool) {
    if std::env::args().any(|arg| arg == "--small") {
        let mut cameras =
            world.query_filtered::<&Camera, With<mini_metro::presentation::scene::MapCamera>>();
        let size = cameras
            .iter(world)
            .find_map(|camera| camera.logical_viewport_size())
            .unwrap();
        assert!(
            size.x <= 650. && size.y <= 490.,
            "Viewport was not compact: {size:?}"
        );
    }
    assert!(
        world
            .query::<&Text2d>()
            .iter(world)
            .any(|text| text.0 == "EVOLUÇÃO DA REDE")
    );
    world.spawn(Screenshot::primary_window()).observe(
        move |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
            event
                .image
                .clone()
                .try_into_dynamic()
                .unwrap()
                .save(artifacts::path(
                    match (std::env::args().any(|arg| arg == "--small"), night) {
                        (true, true) => "/tmp/mini-metro-statistics-small-night.png",
                        (true, false) => "/tmp/mini-metro-statistics-small-day.png",
                        (false, true) => "/tmp/mini-metro-statistics-night.png",
                        (false, false) => "/tmp/mini-metro-statistics-day.png",
                    },
                ))
                .unwrap();
            scenario.captures += 1;
        },
    );
}
fn drive(world: &mut World) {
    let frame = {
        let mut scenario = world.resource_mut::<Scenario>();
        scenario.frame += 1;
        scenario.frame
    };
    match frame {
        5 => {
            world.resource_mut::<PassengerDemand>().enabled = false;
            if std::env::args().any(|arg| arg == "--small") {
                let scale = world
                    .query::<&Window>()
                    .single(world)
                    .unwrap()
                    .scale_factor();
                let mut camera = world
                    .query_filtered::<&mut Camera, With<mini_metro::presentation::scene::MapCamera>>()
                    .single_mut(world)
                    .unwrap();
                camera.viewport = Some(bevy::camera::Viewport {
                    physical_size: UVec2::new((640. * scale) as u32, (480. * scale) as u32),
                    ..default()
                });
            }
        }
        10 | 20 | 30 | 40 | 50 => {
            let day = frame / 10;
            world.resource_mut::<GameClock>().elapsed = (day as f32 - 1.) * DAY_SECONDS + 6.;
            let delivered = (day * (day + 1)) as u64;
            let waiting = day * 2;
            let mut queues = world.query::<&mut StationQueue>();
            for mut queue in queues.iter_mut(world) {
                queue.passengers.clear();
            }
            let mut queue = queues.iter_mut(world).next().unwrap();
            queue
                .passengers
                .extend(std::iter::repeat_n(Passenger::new(Shape::Square), waiting));
            let mut stats = world.resource_mut::<PassengerStats>();
            stats.delivered = delivered;
            stats.delivered_distance = (day * day * 100) as f64;
            stats.train_distance = (day * 300) as f64;
            stats.delivered_waiting = (day * day * 4) as f64;
            stats.delivered_transfers = (day * (day + 1) / 2) as u64;
            stats.generated = delivered + waiting as u64;
        }
        55 => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyG),
        56 => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(KeyCode::KeyG),
        60 => {
            assert_eq!(
                *world.resource::<State<GameState>>().get(),
                GameState::Statistics
            );
            world.resource_mut::<Scenario>().frozen_clock = world.resource::<GameClock>().elapsed;
        }
        65 => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::ArrowRight),
        66 => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(KeyCode::ArrowRight),
        67 => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Space),
        68 => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(KeyCode::Space),
        70 => {
            assert_eq!(
                world
                    .resource::<mini_metro::application::statistics::StatisticsView>()
                    .metric,
                mini_metro::game::statistics::GraphMetric::Waiting
            );
            assert!(
                world
                    .query::<&Text2d>()
                    .iter(world)
                    .any(|text| text.0 == "ESPERA MÉDIA")
            );
        }
        72 => click(
            world,
            SessionAction::ToggleStatistic(mini_metro::game::statistics::GraphMetric::Transfers),
        ),
        73 => world
            .resource_mut::<ButtonInput<MouseButton>>()
            .release(MouseButton::Left),
        77 => {
            assert_eq!(
                world
                    .resource::<mini_metro::application::statistics::StatisticsView>()
                    .metric,
                mini_metro::game::statistics::GraphMetric::DailyTrips
            );
            assert!(
                world
                    .query::<&Text2d>()
                    .iter(world)
                    .any(|text| text.0 == "BALDEAÇÕES POR VIAGEM")
            );
            assert!(
                world
                    .resource::<mini_metro::application::statistics::StatisticsView>()
                    .enabled[mini_metro::game::statistics::GraphMetric::Transfers.index()]
            );
            assert!(
                world
                    .resource::<mini_metro::application::statistics::StatisticsView>()
                    .enabled[mini_metro::game::statistics::GraphMetric::Waiting.index()]
            );
        }
        74 => click(
            world,
            SessionAction::ToggleStatistic(mini_metro::game::statistics::GraphMetric::DailyTrips),
        ),
        75 => world
            .resource_mut::<ButtonInput<MouseButton>>()
            .release(MouseButton::Left),
        80 => {
            let view = world.resource::<mini_metro::application::statistics::StatisticsView>();
            assert_eq!(
                view.metric,
                mini_metro::game::statistics::GraphMetric::DailyTrips
            );
            assert!(view.enabled[mini_metro::game::statistics::GraphMetric::DailyTrips.index()]);
            let history = world.resource::<SessionHistory>();
            assert_eq!(history.value(history.days.len() - 1, view.metric), 10.);
            assert_eq!(
                world.resource::<GameClock>().elapsed,
                world.resource::<Scenario>().frozen_clock
            );
            assert!(
                world
                    .query::<&Text2d>()
                    .iter(world)
                    .any(|text| text.0 == "DADOS DA REDE")
            );
            capture_comparison(world, "/tmp/mini-metro-statistics-during-play.png");
        }
        85 => {
            let position = world
                .query::<(
                    &mini_metro::presentation::interaction::UiButton,
                    &GlobalTransform,
                )>()
                .iter(world)
                .find(|(button, _)| button.action == SessionAction::CloseStatistics)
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
        86 => world
            .resource_mut::<ButtonInput<MouseButton>>()
            .release(MouseButton::Left),
        95 => {
            assert_eq!(
                *world.resource::<State<GameState>>().get(),
                GameState::Playing
            );
            assert!(
                world.resource::<GameClock>().elapsed > world.resource::<Scenario>().frozen_clock
            );
        }
        100 => {
            let history = world.resource::<SessionHistory>();
            assert_eq!(history.days.len(), 5);
            assert_eq!(history.daily_deliveries(4), 10);
            assert!((history.daily_trip_distance(4) - 90.).abs() < 0.001);
            assert!((history.daily_waiting(4) - 3.6).abs() < 0.001);
            assert!((history.daily_transfers(4) - 0.5).abs() < 0.001);
            assert_eq!(history.peak_station_queue, 10);
            *world.resource_mut::<GameResult>() = GameResult {
                delivered: 30,
                days: 5,
                station: None,
            };
            world
                .resource_mut::<NextState<GameState>>()
                .set(GameState::GameOver);
        }
        120 => capture(world, false),
        130 => {
            world.write_message(SessionAction::NextStatistic);
        }
        150 => world.resource_mut::<Appearance>().night = true,
        160 => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyG),
        161 => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(KeyCode::KeyG),
        190 => capture_comparison(world, "/tmp/mini-metro-statistics-comparison-night.png"),
        200 => {
            world.write_message(SessionAction::CloseStatistics);
        }
        225 => capture(world, true),
        250 => {
            assert_eq!(world.resource::<Scenario>().captures, 4);
            world.write_message(SessionAction::NewGame);
        }
        260 => {
            let history = world.resource::<SessionHistory>();
            assert_eq!(history.days.len(), 1);
            assert_eq!(history.days[0].delivered, 0);
            assert_eq!(history.peak_station_queue, 0);
            println!(
                "Verified five daily samples, daily delivery deltas, peak queue, result graphs in both themes and clean restart"
            );
            world.write_message(AppExit::Success);
        }
        _ => {}
    }
}

fn click(world: &mut World, action: SessionAction) {
    let position = world
        .query::<(
            &mini_metro::presentation::interaction::UiButton,
            &GlobalTransform,
        )>()
        .iter(world)
        .find(|(button, _)| button.action == action)
        .unwrap()
        .1
        .translation();
    let mut cameras = world
        .query_filtered::<(&Camera, &GlobalTransform), With<mini_metro::presentation::scene::MapCamera>>();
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

fn capture_comparison(world: &mut World, path: &'static str) {
    assert_eq!(
        *world.resource::<State<GameState>>().get(),
        GameState::Statistics
    );
    assert!(
        world
            .query::<&Text2d>()
            .iter(world)
            .any(|text| text.0 == "DADOS DA REDE")
    );
    world.spawn(Screenshot::primary_window()).observe(
        move |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
            event
                .image
                .clone()
                .try_into_dynamic()
                .unwrap()
                .save(artifacts::path(path))
                .unwrap();
            scenario.captures += 1;
        },
    );
}

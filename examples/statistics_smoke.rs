//! Native daily-history result rendering, including night palette and session reset.
#[path = "support/artifacts.rs"]
mod artifacts;
#[macro_use]
#[path = "support/scenario.rs"]
mod scenario;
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
    captures: usize,
    frozen_clock: f64,
}
fn main() {
    mini_metro::build_app()
        .add_plugins(scenario::SupportPlugin)
        .insert_state(GameState::Playing)
        .insert_resource(SessionStatus { started: true })
        .insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_millis(20),
        ))
        .init_resource::<Scenario>()
        .add_systems(
            PreUpdate,
            drive
                .after(bevy::input::InputSystems)
                .run_if(scenario::ready),
        )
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
    world.resource_scope(|world, mut flow: Mut<scenario::Flow>| advance_scenario(world, &mut flow));
}

fn advance_scenario(world: &mut World, flow: &mut scenario::Flow) {
    scenario::focus(world);
    let stage = flow.step(&[
        "configure statistics view",
        "record day 1",
        "record day 2",
        "record day 3",
        "record day 4",
        "record day 5",
        "open comparison by key",
        "release comparison key",
        "verify comparison modal",
        "press next metric",
        "release next metric",
        "press metric toggle",
        "release metric toggle",
        "verify metric selection",
        "click transfers toggle",
        "release transfers toggle",
        "click trips toggle",
        "release trips toggle",
        "verify active metrics",
        "capture comparison",
        "click comparison close",
        "release comparison close",
        "verify resumed statistics",
        "verify recorded days",
        "capture daytime statistics",
        "next statistic",
        "enable night",
        "open night comparison",
        "release night comparison key",
        "capture night comparison",
        "close night comparison",
        "capture night statistics",
        "restart statistics session",
        "verify clean statistics",
    ]);

    match stage {
        "configure statistics view" => {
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
        "record day 1" | "record day 2" | "record day 3" | "record day 4" | "record day 5" => {
            let day = stage
                .strip_prefix("record day ")
                .unwrap()
                .parse::<usize>()
                .unwrap();
            world.resource_mut::<GameClock>().elapsed = (day as f64 - 1.) * DAY_SECONDS + 6.;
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
        "open comparison by key" | "open night comparison" => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyG),
        "release comparison key" | "release night comparison key" => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(KeyCode::KeyG),
        "verify comparison modal" => {
            await_equal!(
                flow,
                *world.resource::<State<GameState>>().get(),
                GameState::Statistics
            );
            world.resource_mut::<Scenario>().frozen_clock = world.resource::<GameClock>().elapsed;
        }
        "press next metric" => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::ArrowRight),
        "release next metric" => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(KeyCode::ArrowRight),
        "press metric toggle" => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Space),
        "release metric toggle" => world
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(KeyCode::Space),
        "verify metric selection" => {
            await_equal!(
                flow,
                world
                    .resource::<mini_metro::application::statistics::StatisticsView>()
                    .metric,
                mini_metro::game::statistics::GraphMetric::Waiting
            );
            await_condition!(
                flow,
                world
                    .query::<&Text2d>()
                    .iter(world)
                    .any(|text| text.0 == "ESPERA MÉDIA")
            );
        }
        "click transfers toggle" => await_click!(
            flow,
            world,
            SessionAction::ToggleStatistic(mini_metro::game::statistics::GraphMetric::Transfers),
        ),
        "release transfers toggle" | "release trips toggle" | "release comparison close" => world
            .resource_mut::<ButtonInput<MouseButton>>()
            .release(MouseButton::Left),
        "click trips toggle" => await_click!(
            flow,
            world,
            SessionAction::ToggleStatistic(mini_metro::game::statistics::GraphMetric::DailyTrips),
        ),
        "verify active metrics" => {
            await_equal!(
                flow,
                world
                    .resource::<mini_metro::application::statistics::StatisticsView>()
                    .metric,
                mini_metro::game::statistics::GraphMetric::DailyTrips
            );
            await_condition!(
                flow,
                world
                    .query::<&Text2d>()
                    .iter(world)
                    .any(|text| text.0 == "BALDEAÇÕES POR VIAGEM")
            );
            await_condition!(
                flow,
                world
                    .resource::<mini_metro::application::statistics::StatisticsView>()
                    .enabled[mini_metro::game::statistics::GraphMetric::Transfers.index()]
            );
            await_condition!(
                flow,
                world
                    .resource::<mini_metro::application::statistics::StatisticsView>()
                    .enabled[mini_metro::game::statistics::GraphMetric::Waiting.index()]
            );
        }
        "capture comparison" => {
            let view = world.resource::<mini_metro::application::statistics::StatisticsView>();
            await_equal!(
                flow,
                view.metric,
                mini_metro::game::statistics::GraphMetric::DailyTrips
            );
            await_condition!(
                flow,
                view.enabled[mini_metro::game::statistics::GraphMetric::DailyTrips.index()]
            );
            let history = world.resource::<SessionHistory>();
            await_equal!(
                flow,
                history.value(history.days.len() - 1, view.metric),
                10.
            );
            await_equal!(
                flow,
                world.resource::<GameClock>().elapsed,
                world.resource::<Scenario>().frozen_clock
            );
            await_condition!(
                flow,
                world
                    .query::<&Text2d>()
                    .iter(world)
                    .any(|text| text.0 == "DADOS DA REDE")
            );
            capture_comparison(world, "/tmp/mini-metro-statistics-during-play.png");
        }
        "click comparison close" => {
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
        "verify resumed statistics" => {
            await_equal!(
                flow,
                *world.resource::<State<GameState>>().get(),
                GameState::Playing
            );
            await_condition!(
                flow,
                world.resource::<GameClock>().elapsed > world.resource::<Scenario>().frozen_clock
            );
        }
        "verify recorded days" => {
            let history = world.resource::<SessionHistory>();
            await_equal!(flow, history.days.len(), 5);
            await_equal!(flow, history.daily_deliveries(4), 10);
            await_condition!(flow, (history.daily_trip_distance(4) - 90.).abs() < 0.001);
            await_condition!(flow, (history.daily_waiting(4) - 3.6).abs() < 0.001);
            await_condition!(flow, (history.daily_transfers(4) - 0.5).abs() < 0.001);
            await_equal!(flow, history.peak_station_queue, 10);
            *world.resource_mut::<GameResult>() = GameResult {
                delivered: 30,
                days: 5,
                station: None,
            };
            world
                .resource_mut::<NextState<GameState>>()
                .set(GameState::GameOver);
        }
        "capture daytime statistics" => capture(world, false),
        "next statistic" => {
            world.write_message(SessionAction::NextStatistic);
        }
        "enable night" => world.resource_mut::<Appearance>().night = true,
        "capture night comparison" => {
            capture_comparison(world, "/tmp/mini-metro-statistics-comparison-night.png")
        }
        "close night comparison" => {
            world.write_message(SessionAction::CloseStatistics);
        }
        "capture night statistics" => {
            await_equal!(
                flow,
                *world.resource::<State<GameState>>().get(),
                GameState::GameOver
            );
            await_condition!(
                flow,
                world
                    .query::<&Text2d>()
                    .iter(world)
                    .any(|t| t.0 == "EVOLUÇÃO DA REDE")
            );
            capture(world, true);
        }
        "restart statistics session" => {
            await_equal!(flow, world.resource::<Scenario>().captures, 4);
            world.write_message(SessionAction::NewGame);
        }
        "verify clean statistics" => {
            let history = world.resource::<SessionHistory>();
            await_equal!(flow, history.days.len(), 1);
            await_equal!(flow, history.days[0].delivered, 0);
            await_equal!(flow, history.peak_station_queue, 0);
            println!(
                "Verified five daily samples, daily delivery deltas, peak queue, result graphs in both themes and clean restart"
            );
            world.write_message(AppExit::Success);
        }
        _ => return,
    }
    flow.advance();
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

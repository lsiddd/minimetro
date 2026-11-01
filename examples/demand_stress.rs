//! Headless demand workload. Timings are diagnostics, not a rendered FPS benchmark.
use bevy::{prelude::*, state::app::StatesPlugin, time::TimeUpdateStrategy};
use mini_metro::game::{
    modes::{GameMode, ModeSelection},
    network::Network,
    passengers::{PassengerDemand, PassengerStats, PassengersPlugin, StationQueue},
    simulation::SimulationPlugin,
    state::{GameClock, GameState, GameStatePlugin},
    stations::{Shape, Station},
};
pub fn scenario_main() {
    let count = crate::case_args()
        .nth(1)
        .map(|arg| {
            arg.parse::<usize>()
                .expect("Station count must be an integer")
        })
        .unwrap_or(1000)
        .max(3);
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        StatesPlugin,
        GameStatePlugin,
        SimulationPlugin,
        PassengersPlugin,
    ))
    .init_resource::<Network>()
    .insert_state(GameState::Playing)
    .insert_resource(PassengerDemand::seeded(42))
    .insert_resource(TimeUpdateStrategy::ManualDuration(
        std::time::Duration::from_secs_f64(1. / 60.),
    ));
    app.world_mut().resource_mut::<ModeSelection>().active = GameMode::Endless;
    for index in 0..count {
        let shape = match index % 6 {
            0..=2 => Shape::Circle,
            3 | 4 => Shape::Triangle,
            _ => Shape::Square,
        };
        app.world_mut().spawn(Station {
            shape,
            position: Vec2::new(index as f32 * 150., 0.),
        });
    }
    app.update();
    app.update();
    let started = std::time::Instant::now();
    for _ in 0..600 {
        app.update();
    }
    let elapsed = started.elapsed();
    let world = app.world_mut();
    let mut queues = world.query::<(&Station, &StationQueue)>();
    assert_eq!(queues.iter(world).count(), count);
    let waiting: usize = queues
        .iter(world)
        .map(|(_, queue)| queue.passengers.len())
        .sum();
    for (station, queue) in queues.iter(world) {
        assert!(
            queue
                .passengers
                .iter()
                .all(|passenger| passenger.destination != station.shape)
        );
        if station.shape == Shape::Triangle {
            assert!(
                queue
                    .passengers
                    .iter()
                    .all(|passenger| passenger.destination == Shape::Circle)
            );
        }
    }
    let stats = world.resource::<PassengerStats>();
    assert_eq!(stats.generated, waiting as u64);
    assert_eq!(stats.delivered, 0);
    assert!(stats.generated > 0);
    assert!(world.resource::<GameClock>().elapsed >= 9.9);
    println!(
        "Verified {count} stations over 600 simulation frames: {waiting} passengers conserved, valid destinations; {:.2} ms/frame headless in this build",
        elapsed.as_secs_f64() * 1000. / 600.
    );
}

//! Deterministic simulation host and public agent boundary.
pub use metro_core::game;
pub mod application;
use application::ApplicationPlugin;
use bevy::{ecs::schedule::ScheduleLabel, prelude::*, state::app::StatesPlugin};
use game::GamePlugin;
/// Builds the same simulation and use cases without windows, input, audio or filesystem access.
pub fn build_headless_app() -> App {
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins.set(bevy::app::TaskPoolPlugin {
            task_pool_options: bevy::app::TaskPoolOptions::with_num_threads(2),
        }),
        StatesPlugin,
        GamePlugin,
        ApplicationPlugin,
    ));
    // Fixed simulation phases are ordered and short. Scheduling them on a pool
    // costs more than executing them locally; independent headless worlds can
    // still run concurrently in their owning threads. Desktop keeps its normal
    // executor and no process-wide task pool is reconfigured here.
    // Every phase belongs to this world's owner. Parallelism is across worlds;
    // dispatching the small frame/bookkeeping systems to a second pool each
    // tick adds synchronization without useful parallel work.
    for label in [
        First.intern(),
        PreUpdate.intern(),
        StateTransition.intern(),
        FixedFirst.intern(),
        FixedPreUpdate.intern(),
        FixedUpdate.intern(),
        FixedPostUpdate.intern(),
        FixedLast.intern(),
        Update.intern(),
        PostUpdate.intern(),
        Last.intern(),
    ] {
        app.edit_schedule(label, |schedule| {
            schedule.set_executor(bevy::ecs::schedule::SingleThreadedExecutor::default());
        });
    }
    app
}

/// A deterministic host, including initial station placement and subsequent restarts.
/// Explicit resources inserted by the caller afterwards retain their usual precedence.
pub fn build_seeded_headless_app(seed: u64) -> App {
    let mut app = build_headless_app();
    configure_seed(&mut app, seed);
    app
}

pub fn configure_seed(app: &mut App, seed: u64) {
    use crate::game::{
        passengers::PassengerDemand, progression::WeeklyProgress, random::SessionSeed,
        stations::CityGenerator,
    };
    app.insert_resource(SessionSeed(Some(seed)))
        .insert_resource(CityGenerator::seeded(seed))
        .insert_resource(PassengerDemand::seeded(seed))
        .insert_resource(WeeklyProgress::seeded(seed));
}

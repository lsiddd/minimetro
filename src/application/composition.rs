//! Application assembly and ordering between simulation and presentation adapters.
use crate::{
    application::ApplicationPlugin,
    game::GamePlugin,
    presentation::{PresentationPlugin, config},
};
use bevy::{
    ecs::schedule::ScheduleLabel,
    prelude::*,
    state::app::StatesPlugin,
    window::{PresentMode, WindowResolution},
};

/// Builds the graphical application without touching desktop save files.
pub fn build_app() -> App {
    let mut app = App::new();
    app.add_plugins(DefaultPlugins.set(WindowPlugin {
        primary_window: Some(Window {
            title: config::WINDOW_TITLE.to_owned(),
            resolution: WindowResolution::new(config::WINDOW_WIDTH, config::WINDOW_HEIGHT),
            present_mode: PresentMode::AutoVsync,
            resizable: true,
            ..default()
        }),
        ..default()
    }))
    .add_plugins((
        GamePlugin,
        ApplicationPlugin,
        PresentationPlugin,
        crate::platform::audio::AudioPlaybackPlugin,
    ));
    if let Some(seed) = std::env::var_os("MINIMETRO_SEED") {
        configure_seed(
            &mut app,
            seed.to_str()
                .expect("MINIMETRO_SEED must be UTF-8")
                .parse()
                .expect("MINIMETRO_SEED must be a u64"),
        );
    }
    configure_presentation(&mut app);
    app
}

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

fn configure_seed(app: &mut App, seed: u64) {
    use crate::game::{
        passengers::PassengerDemand, progression::WeeklyProgress, random::SessionSeed,
        stations::CityGenerator,
    };
    app.insert_resource(SessionSeed(Some(seed)))
        .insert_resource(CityGenerator::seeded(seed))
        .insert_resource(PassengerDemand::seeded(seed))
        .insert_resource(WeeklyProgress::seeded(seed));
}

fn configure_presentation(app: &mut App) {
    use crate::{
        application::session::SessionActionsSet,
        game::schedule::GameSet,
        presentation::{input, vehicle_input},
    };
    app.configure_sets(
        Update,
        (
            GameSet::FleetCommands
                .after(vehicle_input::VehicleInputSet)
                .before(input::MapInputSet),
            GameSet::EditingCommands.after(input::MapInputSet),
            GameSet::Transfers.after(input::MapInputSet),
            SessionActionsSet.before(input::MapInputSet),
        ),
    );
}

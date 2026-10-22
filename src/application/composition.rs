//! Application assembly and ordering between simulation and presentation adapters.
use crate::{
    application::ApplicationPlugin,
    game::GamePlugin,
    presentation::{PresentationPlugin, config},
};
use bevy::{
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
    app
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

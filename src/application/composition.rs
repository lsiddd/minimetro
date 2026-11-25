//! Application assembly and ordering between simulation and presentation adapters.
use crate::{
    application::ApplicationPlugin,
    game::GamePlugin,
    presentation::{PresentationPlugin, config, input_schedule},
};
use bevy::{
    prelude::*,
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
        metro_sim::configure_seed(
            &mut app,
            seed.to_str()
                .expect("MINIMETRO_SEED must be UTF-8")
                .parse()
                .expect("MINIMETRO_SEED must be a u64"),
        );
    }
    input_schedule::configure_game_commands(&mut app);
    app
}

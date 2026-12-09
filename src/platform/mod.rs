//! Desktop devices and persistent storage.
pub mod agent;
pub mod audio;
pub(crate) mod exports;
pub mod focus;
pub mod human_panel;
mod local_files;
pub mod persistence;
pub mod preferences;
pub mod synth;

use bevy::prelude::*;

/// Desktop session integration, opt-in so tests and examples never overwrite user saves.
pub struct DesktopPlugin;
impl Plugin for DesktopPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins((
            preferences::PreferencesPlugin,
            focus::FocusPausePlugin,
            persistence::SessionPersistencePlugin::default(),
        ));
    }
}

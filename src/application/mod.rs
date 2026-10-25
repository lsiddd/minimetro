//! Session use cases and application coordination.
pub mod agent;
pub mod agent_runtime;
pub mod audio;
pub mod composition;
pub mod guide;
pub mod media;
pub mod passenger_view;
pub mod session;
pub mod settings;
pub mod statistics;

use crate::game::schedule::GameSet;

use bevy::prelude::*;

pub struct ApplicationPlugin;
impl Plugin for ApplicationPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(session::SessionPlugin);
    }
}

/// Ordering shared by graphical and headless session hosts.
pub(crate) fn configure_session(app: &mut App) {
    app.configure_sets(
        Update,
        (
            GameSet::FleetCommands.after(session::SessionActionsSet),
            GameSet::EditingCommands.after(session::SessionActionsSet),
            GameSet::Transfers.after(session::SessionActionsSet),
            GameSet::Statistics.after(session::SessionActionsSet),
        ),
    );
}

/// A user-visible notice emitted by an adapter, rendered when a notification UI is installed.
#[derive(Event)]
pub struct Notification(pub String);

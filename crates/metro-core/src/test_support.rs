//! Bounded worker pools shared by focused unit-test fixtures.
use bevy::prelude::*;

pub(crate) fn minimal_plugins() -> bevy::app::PluginGroupBuilder {
    MinimalPlugins.set(bevy::app::TaskPoolPlugin {
        task_pool_options: bevy::app::TaskPoolOptions::with_num_threads(2),
    })
}

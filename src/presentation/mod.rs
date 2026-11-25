//! Input, camera and audiovisual presentation.
pub mod agent;
pub mod appearance;
pub mod audio;
pub mod bypass;
pub mod config;
pub mod creative_input;
mod effects;
pub mod input;
pub(crate) mod input_schedule;
pub mod interaction;
pub mod keyboard;
pub mod layout;
pub mod palette;
pub mod photo;
pub mod rail_mesh;
pub mod rendering;
pub mod scene;
pub mod shapes;
pub mod terrain_rendering;
pub mod timelapse;
pub mod ui;
pub mod vehicle_input;
pub mod view;

use bevy::prelude::*;

pub struct PresentationPlugin;
impl Plugin for PresentationPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins((
            agent::AgentControlsPlugin,
            interaction::InteractionPlugin,
            keyboard::KeyboardActionsPlugin,
            terrain_rendering::TerrainRenderingPlugin,
            input::MapInputPlugin,
            rendering::RenderingPlugin,
            vehicle_input::VehicleInputPlugin,
            ui::GameUiPlugin,
            creative_input::CreativeInputPlugin,
            audio::AudioScorePlugin,
            view::MapViewPlugin,
            appearance::AppearancePlugin,
            effects::SceneEffectsPlugin,
            photo::PhotoPlugin,
            timelapse::TimelapsePlugin,
        ));
    }
}

//! Minimal vector/text interface. Buttons share the session action API with keys.
use crate::{
    application::session::SessionAction,
    game::{
        passengers::PassengerStats,
        state::{GameClock, GameResult, GameState, SessionStatus},
    },
    presentation::{
        input::{MapInputSet, PointerState},
        interaction::{UiButton, UiHover},
        scene::MapCamera,
    },
};
mod city_preview;
mod hud;
mod statistic_plot;
mod stock_icons;
use crate::presentation::appearance::{ThemeMaterials, ThemeRole};
use bevy::prelude::*;

mod assets;
mod buttons;
mod components;
mod layout;
mod localization;
mod screens;
mod text;
mod text_metrics;

pub use assets::FontProvenance;
use assets::{UiAssets, setup_assets};
use buttons::buttons;
use components::*;
use layout::{assign_layers, layout_ui};
use screens::build_ui;
use text::{fade_text, update_text};

pub struct GameUiPlugin;
impl Plugin for GameUiPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<HoverHint>()
            .init_resource::<crate::presentation::palette::LineMaterials>()
            .init_resource::<crate::presentation::view::MapView>()
            .init_resource::<ThemeMaterials>()
            .init_resource::<crate::presentation::layout::HudLayout>()
            .add_systems(Startup, setup_assets)
            .add_systems(
                PostUpdate,
                assign_layers.before(bevy::transform::TransformSystems::Propagate),
            )
            .add_systems(
                Update,
                (
                    build_ui,
                    layout_ui,
                    city_preview::animate,
                    update_text,
                    update_agent,
                    buttons,
                    fade_text,
                    localization::localize,
                )
                    .chain()
                    .after(crate::presentation::view::ViewUpdate)
                    .after(crate::game::statistics::StatisticsSet)
                    .before(MapInputSet),
            );
    }
}

fn update_agent(
    status: Option<Res<crate::application::agent_runtime::AgentStatus>>,
    mut labels: Query<&mut Text2d, With<AgentLabel>>,
) {
    let value = status
        .as_ref()
        .map_or_else(String::new, |status| status.label());
    for mut text in &mut labels {
        if text.0 != value {
            text.0.clone_from(&value);
        }
    }
}

#[cfg(test)]
pub(crate) mod tests;

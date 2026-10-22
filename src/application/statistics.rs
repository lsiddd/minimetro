//! Navigation state for the statistics screen.
use crate::game::statistics::GraphMetric;
use bevy::prelude::*;

#[derive(Resource)]
pub struct StatisticsView {
    pub return_to: crate::game::state::GameState,
    pub metric: GraphMetric,
    pub enabled: [bool; GraphMetric::ALL.len()],
}
impl Default for StatisticsView {
    fn default() -> Self {
        Self {
            return_to: crate::game::state::GameState::Menu,
            metric: GraphMetric::Distance,
            enabled: [true, false, false, true, true, false, false, false, false],
        }
    }
}

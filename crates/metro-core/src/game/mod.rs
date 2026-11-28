//! Game rules, data and ECS simulation.
pub mod allocation;
pub mod commands;
pub(crate) mod corridors;
pub mod creative;
pub(crate) mod departure;
pub mod expansion;
pub mod fleet;
pub mod geometry;
pub(crate) mod growth;
pub mod interchanges;
pub mod islands;
pub(crate) mod journeys;
pub mod maps;
pub mod modes;
pub mod motion;
pub mod network;
pub mod passengers;
pub mod pathfinding;
pub mod placement;
pub mod progression;
pub mod random;
pub mod records;
pub(crate) mod river_ribbon;
pub mod schedule;
pub(crate) mod serialization;
pub mod simulation;
pub mod state;
pub mod stations;
pub mod statistics;
pub mod terminals;
pub mod terrain;
pub mod tracks;
pub mod traffic;
pub mod transfers;

use bevy::prelude::*;

/// Shared model defaults, also usable by small plugin fixtures without presentation.
pub struct GameResourcesPlugin;
impl Plugin for GameResourcesPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<network::Network>()
            .init_resource::<random::SessionSeed>()
            .init_resource::<state::GameClock>()
            .init_resource::<state::GameResult>()
            .init_resource::<state::SessionStatus>()
            .init_resource::<maps::MapSelection>()
            .init_resource::<modes::ModeSelection>()
            .init_resource::<modes::Efficiency>()
            .init_resource::<terrain::Terrain>()
            .init_resource::<terrain::TunnelBudget>()
            .init_resource::<stations::CityGenerator>()
            .init_resource::<fleet::Fleet>()
            .init_resource::<fleet::StockReservations>()
            .init_resource::<progression::WeeklyProgress>()
            .init_resource::<interchanges::InterchangeStock>()
            .init_resource::<interchanges::InterchangeUsage>()
            .init_resource::<passengers::PassengerDemand>()
            .init_resource::<passengers::PassengerStats>()
            .init_resource::<pathfinding::Routing>()
            .init_resource::<creative::CreativeEditor>()
            .init_resource::<records::Records>()
            .init_resource::<records::AchievementProgress>()
            .init_resource::<records::ScoreScope>()
            .init_resource::<statistics::SessionHistory>()
            .add_message::<fleet::FleetCommand>();
    }
}

/// Complete simulation. Requires time and state plugins, never a window or input devices.
pub struct GamePlugin;
impl Plugin for GamePlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<GameResourcesPlugin>() {
            app.add_plugins(GameResourcesPlugin);
        }
        app.add_plugins((
            terrain::TerrainPlugin,
            state::GameStatePlugin,
            stations::StationsPlugin,
            simulation::SimulationPlugin,
            passengers::PassengersPlugin,
            fleet::FleetPlugin,
            progression::ProgressionPlugin,
            interchanges::InterchangesPlugin,
            transfers::TransfersPlugin,
            creative::CreativePlugin,
            records::RecordsPlugin,
            statistics::StatisticsPlugin,
        ));
    }
}

pub mod snapshot;

#[cfg(feature = "test-support")]
pub mod testing;

/// An in-service locomotive cannot be moved onto its current or next directed segment.
pub const RULES_VERSION: u32 = 4;

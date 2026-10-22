//! Metro simulation, split into independently registered Bevy plugins.
pub mod allocation;
pub mod appearance;
pub mod audio;
pub mod bypass;
pub mod config;
mod corridors;
pub mod creative;
pub mod creative_input;
mod departure;
pub mod fleet;
pub mod focus;
pub mod geometry;
mod growth;
pub mod guide;
pub mod input;
pub mod interchanges;
pub mod islands;
mod journeys;
pub mod maps;
pub mod modes;
pub mod network;
pub mod palette;
pub mod passengers;
pub mod pathfinding;
pub mod persistence;
pub mod photo;
mod placement;
pub mod preferences;
pub mod progression;
pub mod rail_mesh;
pub mod random;
pub mod records;
pub mod rendering;
mod river_ribbon;
mod serialization;
pub mod session;
pub mod shapes;
pub mod simulation;
pub mod state;
pub mod stations;
pub mod statistics;
pub mod synth;
pub mod terminals;
pub mod terrain;
pub mod terrain_rendering;
pub mod timelapse;
pub mod tracks;
pub mod traffic;
pub mod transfers;
pub mod ui;
pub mod vehicle_input;
pub mod view;

use bevy::prelude::*;
use bevy::window::{PresentMode, WindowResolution};

/// Builds the desktop application without starting the event loop.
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
    .init_resource::<network::Network>()
    .add_plugins((
        terrain::TerrainPlugin,
        terrain_rendering::TerrainRenderingPlugin,
        state::GameStatePlugin,
        stations::StationsPlugin,
        input::MapInputPlugin,
        rendering::RenderingPlugin,
        simulation::SimulationPlugin,
        passengers::PassengersPlugin,
        session::SessionPlugin,
        fleet::FleetPlugin,
        progression::ProgressionPlugin,
        interchanges::InterchangesPlugin,
        transfers::TransfersPlugin,
        vehicle_input::VehicleInputPlugin,
        ui::GameUiPlugin,
    ));
    app.add_plugins((
        creative::CreativePlugin,
        creative_input::CreativeInputPlugin,
        audio::GameAudioPlugin,
        view::MapViewPlugin,
        appearance::AppearancePlugin,
        records::RecordsPlugin,
        photo::PhotoPlugin,
        statistics::StatisticsPlugin,
        timelapse::TimelapsePlugin,
    ));
    app
}

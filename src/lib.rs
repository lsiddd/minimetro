//! Metro simulation with explicit game, application, presentation and platform boundaries.
pub mod application;
pub use metro_core::game;
pub mod platform;
pub mod presentation;

pub use application::composition::build_app;
pub use metro_sim::{build_headless_app, build_seeded_headless_app};
#[cfg(test)]
mod game_integration;

#[cfg(test)]
use metro_core::test_support;

//! Metro simulation with explicit game, application, presentation and platform boundaries.
pub mod application;
pub mod game;
pub mod platform;
pub mod presentation;

pub use application::composition::{build_app, build_headless_app, build_seeded_headless_app};

#[cfg(test)]
mod test_support;

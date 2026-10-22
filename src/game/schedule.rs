//! Simulation-owned update phases. Cross-layer ordering belongs to application composition.
use bevy::prelude::*;

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GameSet {
    /// Line-based deployment, carriage attachment and recall.
    FleetCommands,
    /// Station edits and permanent interchange installation.
    EditingCommands,
    /// Direct placement and relocations, after fleet commands have been published.
    Transfers,
    /// History sampling after application actions have updated the session.
    Statistics,
}

//! Optional local agent transport and recorded-episode playback.
mod live;
mod replay;

pub use live::{AgentConfig, AgentPlugin};
pub use replay::{ReplayData, ReplayPlugin};

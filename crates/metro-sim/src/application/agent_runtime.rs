//! User-facing runtime state shared by the optional agent adapters and the UI.
use bevy::prelude::*;

#[derive(Resource, Debug, Clone, Default)]
pub struct AgentStatus {
    pub available: bool,
    pub enabled: bool,
    pub connected: bool,
    pub decisions: u64,
    pub rejected: u64,
    pub timeouts: u64,
    pub latency_ms: f64,
    pub message: String,
}

impl AgentStatus {
    pub fn label(&self) -> String {
        if !self.available {
            return String::new();
        }
        format!(
            "AGENTE {} · {} · {:.0} ms · {} decisões · {} recusas · {} prazos\n{}",
            if self.enabled { "ATIVO" } else { "DESLIGADO" },
            if self.connected {
                "conectado"
            } else {
                "aguardando"
            },
            self.latency_ms,
            self.decisions,
            self.rejected,
            self.timeouts,
            self.message,
        )
    }
}

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AgentApplySet;

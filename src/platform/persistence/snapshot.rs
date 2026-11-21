//! Desktop envelope keeps media separate from deterministic game state.
use crate::application::{
    media::{CaptureHistory, History, RestoreHistory},
    session::InteractionRequest,
};
use bevy::prelude::*;
use serde::{Deserialize, Serialize};
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Snapshot {
    simulation: crate::game::snapshot::Snapshot,
    timelapse: Option<History>,
    #[serde(default)]
    daily: Option<crate::application::session::daily::DailyChallenge>,
}
impl Snapshot {
    pub(crate) fn capture(world: &mut World) -> Self {
        let simulation = crate::game::snapshot::Snapshot::capture(world);
        let mut media = CaptureHistory::default();
        world.trigger_ref(&mut media);
        Self {
            simulation,
            timelapse: media.history,
            daily: world
                .get_resource::<crate::application::session::daily::DailyChallenge>()
                .cloned(),
        }
    }
    pub(crate) fn migrate_legacy_rules(&mut self) -> Result<bool, String> {
        self.simulation.migrate_legacy_rules()
    }
    pub(crate) fn validate(&self) -> Result<(), String> {
        self.simulation.validate()
    }
    pub(crate) fn restore(self, world: &mut World) {
        self.simulation.restore(world);
        if let Some(saved) = self.daily {
            let mut daily =
                world.resource_mut::<crate::application::session::daily::DailyChallenge>();
            for (date, score) in saved.results {
                daily.submit(date, score);
            }
        }
        world.trigger(InteractionRequest::Reset);
        if let Some(history) = self.timelapse {
            world.trigger(RestoreHistory(history));
        }
    }
}

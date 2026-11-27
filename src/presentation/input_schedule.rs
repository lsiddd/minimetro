//! Update ordering for map interactions. Each adapter applies its own rules so
//! installing a single plugin also preserves its ordering with other systems.
use crate::{
    application::session::SessionActionsSet,
    game::{schedule::GameSet, statistics::StatisticsSet},
};
use bevy::{
    ecs::{schedule::ScheduleConfigs, system::ScheduleSystem},
    prelude::*,
};

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KeyboardActionsSet;
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ViewUpdate;
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VehicleInputSet;
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MapInputSet;

type Systems = ScheduleConfigs<ScheduleSystem>;

pub(super) fn cancel_draft<M>(systems: impl IntoScheduleConfigs<ScheduleSystem, M>) -> Systems {
    systems
        .before(KeyboardActionsSet)
        .before(SessionActionsSet)
        .before(MapInputSet)
}

pub(super) fn keyboard<M>(systems: impl IntoScheduleConfigs<ScheduleSystem, M>) -> Systems {
    systems.in_set(KeyboardActionsSet).before(SessionActionsSet)
}

pub(super) fn view<M>(systems: impl IntoScheduleConfigs<ScheduleSystem, M>) -> Systems {
    systems
        .in_set(ViewUpdate)
        .after(SessionActionsSet)
        .before(MapInputSet)
        .before(VehicleInputSet)
}

pub(super) fn creative_tools<M>(systems: impl IntoScheduleConfigs<ScheduleSystem, M>) -> Systems {
    systems.after(SessionActionsSet).before(VehicleInputSet)
}

pub(super) fn vehicles<M>(systems: impl IntoScheduleConfigs<ScheduleSystem, M>) -> Systems {
    systems
        .in_set(VehicleInputSet)
        .after(SessionActionsSet)
        .before(MapInputSet)
}

pub(super) fn vehicle_preview<M>(systems: impl IntoScheduleConfigs<ScheduleSystem, M>) -> Systems {
    systems.after(VehicleInputSet)
}

pub(super) fn hud<M>(systems: impl IntoScheduleConfigs<ScheduleSystem, M>) -> Systems {
    // Input uses the same propagated transforms as the frame the player saw.
    // Newly spawned controls acquire their world positions in PostUpdate.
    systems
        .after(ViewUpdate)
        .after(StatisticsSet)
        .after(MapInputSet)
}

pub(super) fn hud_input<M>(systems: impl IntoScheduleConfigs<ScheduleSystem, M>) -> Systems {
    systems.after(ViewUpdate).before(MapInputSet)
}

pub(super) fn photo<M>(systems: impl IntoScheduleConfigs<ScheduleSystem, M>) -> Systems {
    systems.after(SessionActionsSet).before(MapInputSet)
}

/// The desktop applies pending fleet changes between vehicle drags and route edits.
pub(crate) fn configure_game_commands(app: &mut App) {
    app.configure_sets(
        Update,
        (
            GameSet::FleetCommands
                .after(VehicleInputSet)
                .before(MapInputSet),
            GameSet::EditingCommands.after(MapInputSet),
            GameSet::Transfers.after(MapInputSet),
            SessionActionsSet.before(MapInputSet),
        ),
    );
}

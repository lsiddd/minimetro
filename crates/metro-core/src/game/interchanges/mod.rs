//! Permanent station upgrades: larger platform capacity and shorter service dwell.
use crate::game::{
    passengers::StationQueue, progression::WeeklyProgress, state::GameState, stations::Station,
};
use bevy::prelude::*;

pub const INTERCHANGE_CAPACITY: usize = 18;
pub const INTERCHANGE_DWELL: f32 = 0.325;
#[derive(Component, Debug)]
pub struct Interchange;
#[derive(Resource, Default, Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct InterchangeStock {
    pub total: usize,
}
#[derive(Resource, Default, Debug, PartialEq, Eq)]
pub struct InterchangeUsage {
    pub free: usize,
}
#[derive(Message, Debug, Clone, Copy)]
pub struct InstallInterchange(pub Entity);
pub struct InterchangesPlugin;
impl Plugin for InterchangesPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<InterchangeStock>()
            .init_resource::<InterchangeUsage>()
            .add_message::<InstallInterchange>()
            .add_systems(
                Update,
                install.in_set(super::schedule::GameSet::EditingCommands),
            )
            .add_systems(PostUpdate, update_usage);
    }
}
type InstallContext<'w> = (
    crate::game::state::CommandState<'w>,
    Res<'w, WeeklyProgress>,
    Res<'w, InterchangeStock>,
    Res<'w, crate::game::state::GameResult>,
    Option<Res<'w, crate::game::maps::MapSelection>>,
);
fn install(
    mut commands: Commands,
    mut requests: MessageReader<InstallInterchange>,
    context: InstallContext,
    installed: Query<(), With<Interchange>>,
    mut stations: Query<&mut StationQueue, With<Station>>,
    mut trains: Query<(
        &mut crate::game::simulation::Train,
        &crate::game::simulation::RailLeg,
        &crate::game::motion::TrainMotion,
    )>,
) {
    let (state, weekly, stock, result, maps) = context;
    if !matches!(state.get(), GameState::Playing | GameState::Paused)
        || weekly.offers.is_some()
        || result.station.is_some()
    {
        requests.clear();
        return;
    }
    let mut reserved = std::collections::HashSet::new();
    for request in requests.read() {
        if installed.contains(request.0)
            || reserved.contains(&request.0)
            || installed.iter().count() + reserved.len() >= stock.total
        {
            continue;
        }
        if let Ok(mut queue) = stations.get_mut(request.0) {
            queue.capacity = maps.as_ref().map_or(INTERCHANGE_CAPACITY, |m| {
                m.active.rules().interchange_capacity
            });
            for (mut train, leg, motion) in &mut trains {
                if !motion.placement_departure_pending
                    && train.dwell > 0.0
                    && ((train.distance < 0.001 && leg.from == request.0)
                        || (train.distance >= leg.path.length() && leg.to == request.0))
                {
                    train.dwell *= INTERCHANGE_DWELL / crate::game::simulation::STATION_DWELL;
                }
            }
            commands.entity(request.0).insert(Interchange);
            reserved.insert(request.0);
        }
    }
}
pub(super) fn update_usage(
    stock: Res<InterchangeStock>,
    installed: Query<(), With<Interchange>>,
    mut usage: ResMut<InterchangeUsage>,
) {
    let free = stock.total.saturating_sub(installed.iter().count());
    if usage.free != free {
        usage.free = free;
    }
}

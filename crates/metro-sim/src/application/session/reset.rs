//! Session actions are shared by keyboard shortcuts and on-screen buttons.
use crate::game::{
    fleet::{Fleet, StockReservations},
    interchanges::InterchangeStock,
    network::Network,
    passengers::{PassengerDemand, PassengerStats},
    pathfinding::Routing,
    progression::WeeklyProgress,
    simulation::Train,
    state::{GameClock, GameResult, GameState, SessionStatus},
    stations::{CityGenerator, Station, initial_stations},
    terrain::TunnelBudget,
};
use bevy::{ecs::system::SystemParam, prelude::*};

use super::{InteractionRequest, SessionReset};

#[derive(Event, Clone, Copy)]
pub(super) enum ResetSession {
    StartSelected,
    RestartCurrent,
    StartDaily,
}
#[derive(SystemParam)]
pub(super) struct ResetResources<'w> {
    achievements: Res<'w, crate::game::records::AchievementProgress>,
    records: ResMut<'w, crate::game::records::Records>,
    scope: ResMut<'w, crate::game::records::ScoreScope>,
    daily: ResMut<'w, super::daily::DailyChallenge>,
    history: ResMut<'w, crate::game::statistics::SessionHistory>,
    network: ResMut<'w, Network>,
    maps: ResMut<'w, crate::game::maps::MapSelection>,
    modes: ResMut<'w, crate::game::modes::ModeSelection>,
    efficiency: ResMut<'w, crate::game::modes::Efficiency>,
    editor: ResMut<'w, crate::game::creative::CreativeEditor>,
    terrain: ResMut<'w, crate::game::terrain::Terrain>,
    generator: ResMut<'w, CityGenerator>,
    demand: ResMut<'w, PassengerDemand>,
    stats: ResMut<'w, PassengerStats>,
    routing: ResMut<'w, Routing>,
    clock: ResMut<'w, GameClock>,
    result: ResMut<'w, GameResult>,
    status: ResMut<'w, SessionStatus>,
    time: ResMut<'w, Time<Virtual>>,
    tunnels: ResMut<'w, TunnelBudget>,
    fleet: ResMut<'w, Fleet>,
    weekly: ResMut<'w, WeeklyProgress>,
    interchanges: ResMut<'w, InterchangeStock>,
    seed: Res<'w, crate::game::random::SessionSeed>,
}
type SessionEntities = Or<(With<Station>, With<Train>)>;

pub(super) fn reset_session(
    event: On<ResetSession>,
    mut resources: ResetResources,
    state: Res<State<GameState>>,
    mut reservations: ResMut<StockReservations>,
    entities: Query<Entity, SessionEntities>,
    mut commands: Commands,
    mut next: ResMut<NextState<GameState>>,
) {
    use crate::game::{maps::CityMap, modes::GameMode, state::command_state};
    let state = command_state(&state, &next);
    // Older callers retry a paused or finished Daily through NewGame.
    let intent = match *event.event() {
        ResetSession::StartSelected
            if matches!(state, GameState::Paused | GameState::GameOver)
                && resources.modes.active == GameMode::Normal
                && resources.scope.daily.is_some() =>
        {
            ResetSession::RestartCurrent
        }
        intent => intent,
    };
    let date = match intent {
        ResetSession::StartDaily => Some(resources.daily.date),
        ResetSession::RestartCurrent if resources.modes.active == GameMode::Normal => {
            resources.scope.daily
        }
        _ => None,
    };
    // FixedUpdate may have delivered passengers earlier in this same
    // frame. Commit that score before resetting or changing its owner.
    if let Some(date) = resources.scope.daily {
        if super::daily::finished(resources.modes.active, state, &resources.result) {
            resources.daily.submit(date, resources.stats.delivered);
        }
    } else {
        resources.records.submit(
            resources.maps.active,
            resources.modes.active,
            resources.stats.delivered,
        );
    }
    *resources.scope = default();
    resources.scope.daily = date;
    match intent {
        ResetSession::StartDaily => {
            resources.maps.selected = CityMap::London;
            resources.modes.selected = GameMode::Normal;
            resources.maps.active = CityMap::London;
            resources.modes.active = GameMode::Normal;
        }
        ResetSession::StartSelected => {
            if !resources
                .achievements
                .mode_unlocked(resources.maps.selected, resources.modes.selected)
            {
                resources.modes.selected = GameMode::Normal;
            }
            resources.maps.active = resources.maps.selected;
            resources.modes.active = resources.modes.selected;
        }
        ResetSession::RestartCurrent => {}
    }
    *resources.efficiency = default();
    *resources.terrain = resources.maps.active.terrain();
    for e in &entities {
        commands.entity(e).despawn();
    }
    *resources.network = default();
    let rules = resources.maps.active.rules();
    resources.network.unlocked = rules.initial_lines;
    resources.tunnels.total = rules.initial_tunnels;
    *resources.fleet = default();
    resources.fleet.locomotives = rules.initial_lines;
    *resources.interchanges = default();
    if let Some(seed) = date
        .map(super::daily::DailyChallenge::seed_for)
        .or(resources.seed.0)
    {
        *resources.weekly = WeeklyProgress::seeded(seed);
        *resources.generator = CityGenerator::seeded(seed);
        *resources.demand = PassengerDemand::seeded(seed);
    } else {
        *resources.weekly = default();
        *resources.generator = default();
        *resources.demand = default();
    }
    *resources.stats = default();
    *resources.history = default();
    *resources.routing = default();
    *resources.clock = default();
    *resources.result = default();
    *resources.editor = default();
    if resources.modes.active == crate::game::modes::GameMode::Creative {
        resources.network.unlocked = rules.maximum_lines;
        resources.fleet.locomotives = crate::game::creative::UNLIMITED;
        resources.fleet.carriages = crate::game::creative::UNLIMITED;
        resources.tunnels.total = crate::game::creative::UNLIMITED;
        resources.interchanges.total = crate::game::creative::UNLIMITED;
    }
    *reservations = default();
    resources.status.started = true;
    resources.time.set_relative_speed(1.0);
    commands.run_system_cached(initial_stations);
    next.set(GameState::Playing);
    commands.trigger(SessionReset);
    commands.trigger(InteractionRequest::Reset);
}

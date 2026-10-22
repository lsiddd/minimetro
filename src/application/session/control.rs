//! Session transitions and speed, without presentation state.
use super::{InteractionRequest, SessionAction};
use crate::game::{
    maps::MapSelection,
    modes::{GameMode, ModeSelection},
    passengers::PassengerStats,
    progression::WeeklyProgress,
    records::Records,
    state::{GameResult, GameState, SessionStatus},
};
use bevy::prelude::*;

#[derive(Event)]
pub(super) struct Control(pub SessionAction);

pub(super) fn control_session(
    event: On<Control>,
    state: Res<State<GameState>>,
    session: (Res<SessionStatus>, Res<WeeklyProgress>, Res<GameResult>),
    mut time: ResMut<Time<Virtual>>,
    mut next: ResMut<NextState<GameState>>,
    mut commands: Commands,
) {
    let (status, weekly, result) = session;
    let state = crate::game::state::command_state(&state, &next);
    match event.0 {
        SessionAction::Pause if state == GameState::Playing && result.station.is_none() => {
            commands.trigger(InteractionRequest::Pause);
            next.set(GameState::Paused);
        }
        SessionAction::Resume
            if matches!(state, GameState::Paused | GameState::Menu)
                && status.started
                && result.station.is_none() =>
        {
            next.set(if weekly.offers.is_some() {
                GameState::Upgrade
            } else {
                GameState::Playing
            });
        }
        SessionAction::Menu => {
            commands.trigger(InteractionRequest::LeaveMap);
            next.set(GameState::Menu);
        }
        SessionAction::ToggleSpeed if matches!(state, GameState::Playing | GameState::Paused) => {
            let speed = if time.relative_speed() > 1.0 {
                1.0
            } else {
                2.0
            };
            time.set_relative_speed(speed);
        }
        _ => {}
    }
}

#[derive(Event)]
pub(super) struct ContinueEndless;

pub(super) fn continue_endless(
    _event: On<ContinueEndless>,
    state: Res<State<GameState>>,
    mut modes: ResMut<ModeSelection>,
    record: (Res<MapSelection>, Res<PassengerStats>, ResMut<Records>),
    mut result: ResMut<GameResult>,
    mut next: ResMut<NextState<GameState>>,
) {
    if crate::game::state::command_state(&state, &next) != GameState::GameOver {
        return;
    }
    let (maps, stats, mut records) = record;
    records.submit(maps.active, modes.active, stats.delivered);
    modes.active = GameMode::Endless;
    modes.selected = GameMode::Endless;
    *result = default();
    next.set(GameState::Playing);
}

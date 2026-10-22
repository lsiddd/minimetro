//! Map, mode, guide and statistics navigation.
use super::{InteractionRequest, SessionAction};
use crate::{
    application::{
        guide::{Guide, PAGES},
        statistics::StatisticsView,
    },
    game::{
        maps::MapSelection,
        modes::ModeSelection,
        state::{GameResult, GameState, SessionStatus},
    },
};
use bevy::prelude::*;

#[derive(Event)]
pub(super) struct Navigation(pub SessionAction);

pub(super) fn navigate(
    event: On<Navigation>,
    state: Res<State<GameState>>,
    session: (Res<SessionStatus>, Res<GameResult>),
    mut guide: ResMut<Guide>,
    mut statistics: ResMut<StatisticsView>,
    mut next: ResMut<NextState<GameState>>,
    mut commands: Commands,
) {
    let (status, result) = session;
    let state = crate::game::state::command_state(&state, &next);
    match event.0 {
        SessionAction::ToggleStatistic(metric) if state == GameState::Statistics => {
            statistics.metric = metric;
            statistics.enabled[metric.index()] = !statistics.enabled[metric.index()];
        }
        SessionAction::NextStatistic
            if matches!(state, GameState::Statistics | GameState::GameOver) =>
        {
            statistics.metric = statistics.metric.next()
        }
        SessionAction::PreviousStatistic
            if matches!(state, GameState::Statistics | GameState::GameOver) =>
        {
            statistics.metric = statistics.metric.previous()
        }
        SessionAction::OpenStatistics
            if status.started
                && matches!(
                    state,
                    GameState::Playing | GameState::Paused | GameState::GameOver
                ) =>
        {
            statistics.return_to = result.return_state(state);
            commands.trigger(InteractionRequest::LeaveMap);
            next.set(GameState::Statistics);
        }
        SessionAction::CloseStatistics if state == GameState::Statistics => {
            next.set(statistics.return_to)
        }
        SessionAction::OpenGuide
            if matches!(
                state,
                GameState::Menu | GameState::Playing | GameState::Paused | GameState::GameOver
            ) =>
        {
            guide.page = 0;
            guide.return_to = result.return_state(state);
            commands.trigger(InteractionRequest::LeaveMap);
            next.set(GameState::Guide);
        }
        SessionAction::CloseGuide if state == GameState::Guide => next.set(guide.return_to),
        SessionAction::GuidePage(forward) if state == GameState::Guide => {
            guide.page = if forward {
                (guide.page + 1).min(PAGES.len() - 1)
            } else {
                guide.page.saturating_sub(1)
            };
        }
        _ => {}
    }
}

#[derive(Event)]
pub(super) struct Selection(pub SessionAction);

pub(super) fn select(
    event: On<Selection>,
    state: crate::game::state::CommandState,
    mut maps: ResMut<MapSelection>,
    mut modes: ResMut<ModeSelection>,
) {
    match event.0 {
        SessionAction::NextMap if *state.get() == GameState::Menu => {
            maps.selected = maps.selected.next()
        }
        SessionAction::PreviousMap if *state.get() == GameState::Menu => {
            maps.selected = maps.selected.previous()
        }
        SessionAction::NextMode if *state.get() == GameState::Menu => {
            modes.selected = modes.selected.next()
        }
        _ => {}
    }
}

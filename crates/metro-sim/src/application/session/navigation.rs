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
    records: Res<crate::game::records::AchievementProgress>,
) {
    match event.0 {
        SessionAction::NextMap | SessionAction::PreviousMap if *state.get() == GameState::Menu => {
            maps.selected = if matches!(event.0, SessionAction::NextMap) {
                maps.selected.next()
            } else {
                maps.selected.previous()
            };
            if !records.mode_unlocked(maps.selected, modes.selected) {
                modes.selected = Default::default();
            }
        }
        SessionAction::SelectMode(mode)
            if *state.get() == GameState::Menu && records.mode_unlocked(maps.selected, mode) =>
        {
            modes.selected = mode
        }
        SessionAction::NextMode if *state.get() == GameState::Menu => {
            let mut candidate = modes.selected.next();
            for _ in 0..4 {
                if records.mode_unlocked(maps.selected, candidate) {
                    break;
                }
                candidate = candidate.next();
            }
            modes.selected = candidate
        }
        _ => {}
    }
}

#[derive(Event)]
pub(super) struct MenuNavigation(pub SessionAction);
pub(super) fn menu_flow(
    event: On<MenuNavigation>,
    state: Res<State<GameState>>,
    mut flow: ResMut<super::MenuFlow>,
    mut daily: ResMut<super::daily::DailyChallenge>,
    mut next: ResMut<NextState<GameState>>,
    mut commands: Commands,
) {
    use super::MenuScreen;
    let current = crate::game::state::command_state(&state, &next);
    match event.0 {
        SessionAction::OpenOptions => {
            flow.return_to = current;
            flow.screen = MenuScreen::Options;
            commands.trigger(InteractionRequest::LeaveMap);
            next.set(GameState::Menu);
        }
        SessionAction::CloseOptions if current == GameState::Menu => {
            flow.screen = MenuScreen::Home;
            next.set(flow.return_to);
        }
        SessionAction::ShowHome if current == GameState::Menu => flow.screen = MenuScreen::Home,
        SessionAction::ShowCities if current == GameState::Menu => flow.screen = MenuScreen::Cities,
        SessionAction::ShowDaily if current == GameState::Menu => {
            daily.refresh_date();
            flow.screen = MenuScreen::Daily;
        }
        SessionAction::ShowModes if current == GameState::Menu => flow.screen = MenuScreen::Modes,
        _ => {}
    }
}

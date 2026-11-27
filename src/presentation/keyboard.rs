//! Keyboard adapter for the same commands used by on-screen controls.
use super::input_schedule;
pub use super::input_schedule::KeyboardActionsSet;
use crate::{
    application::session::{MenuScreen, SessionAction},
    game::{
        progression::WeeklyProgress,
        state::{GameResult, GameState, SessionStatus},
    },
    presentation::input::{MapTool, PointerState},
};
use bevy::prelude::*;

pub struct KeyboardActionsPlugin;
impl Plugin for KeyboardActionsPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Update, input_schedule::keyboard(keyboard_actions));
    }
}

type SessionKeys<'w> = (
    Res<'w, SessionStatus>,
    Res<'w, GameResult>,
    Res<'w, WeeklyProgress>,
    Option<Res<'w, crate::application::session::MenuFlow>>,
);
fn keyboard_actions(
    keys: Res<ButtonInput<KeyCode>>,
    state: Res<State<GameState>>,
    pointer: (
        Res<PointerState>,
        Res<crate::presentation::vehicle_input::VehicleDragState>,
        Res<crate::game::creative::CreativeEditor>,
        Res<crate::application::statistics::StatisticsView>,
    ),
    context: SessionKeys,
    mut actions: MessageWriter<SessionAction>,
) {
    let (status, result, weekly, flow) = context;
    let menu_screen = flow.as_ref().map_or(MenuScreen::Home, |flow| flow.screen);
    let (pointer, vehicle_drag, editor, statistics_view) = pointer;
    if *state.get() == GameState::Upgrade
        && weekly.locomotive_pending
        && (keys.just_pressed(KeyCode::Enter)
            || keys.just_pressed(KeyCode::Digit1)
            || keys.just_pressed(KeyCode::Digit2))
    {
        actions.write(SessionAction::AcknowledgeLocomotive);
        return;
    }
    if *state.get() == GameState::Menu
        && keys.just_pressed(KeyCode::Escape)
        && let Some(flow) = flow
    {
        actions.write(match flow.screen {
            MenuScreen::Options => SessionAction::CloseOptions,
            MenuScreen::Modes => SessionAction::ShowCities,
            _ => SessionAction::ShowHome,
        });
        return;
    }

    if keys.just_pressed(KeyCode::F12) {
        actions.write(SessionAction::TakePhoto);
        return;
    }
    if keys.just_pressed(KeyCode::F11) {
        actions.write(SessionAction::ExportTimelapse);
        return;
    }
    if keys.just_pressed(KeyCode::KeyB) {
        actions.write(SessionAction::ToggleLineColors);
        return;
    }
    if keys.just_pressed(KeyCode::KeyN) {
        actions.write(SessionAction::ToggleNight);
        return;
    }
    if keys.just_pressed(KeyCode::KeyM) {
        actions.write(SessionAction::ToggleAudio);
        return;
    }
    if *state.get() == GameState::Menu
        && menu_screen == MenuScreen::Cities
        && weekly.offers.is_none()
    {
        if keys.just_pressed(KeyCode::ArrowLeft) {
            actions.write(SessionAction::PreviousMap);
            return;
        }
        if keys.just_pressed(KeyCode::ArrowRight) {
            actions.write(SessionAction::NextMap);
            return;
        }
    }
    if *state.get() == GameState::Statistics {
        if keys.just_pressed(KeyCode::Escape)
            || keys.just_pressed(KeyCode::KeyG)
            || keys.just_pressed(KeyCode::Enter)
        {
            actions.write(SessionAction::CloseStatistics);
        } else if keys.just_pressed(KeyCode::ArrowRight) {
            actions.write(SessionAction::NextStatistic);
        } else if keys.just_pressed(KeyCode::ArrowLeft) {
            actions.write(SessionAction::PreviousStatistic);
        } else if keys.just_pressed(KeyCode::Space) {
            actions.write(SessionAction::ToggleStatistic(statistics_view.metric));
        }
        return;
    }
    if keys.just_pressed(KeyCode::KeyG) && weekly.offers.is_none() {
        actions.write(SessionAction::OpenStatistics);
        return;
    }
    if *state.get() == GameState::Guide {
        let action = if keys.just_pressed(KeyCode::Escape)
            || keys.just_pressed(KeyCode::KeyH)
            || keys.just_pressed(KeyCode::F1)
        {
            Some(SessionAction::CloseGuide)
        } else if keys.just_pressed(KeyCode::ArrowRight) || keys.just_pressed(KeyCode::Enter) {
            Some(SessionAction::GuidePage(true))
        } else if keys.just_pressed(KeyCode::ArrowLeft) {
            Some(SessionAction::GuidePage(false))
        } else {
            None
        };
        if let Some(action) = action {
            actions.write(action);
        }
        return;
    }
    if (keys.just_pressed(KeyCode::KeyH) || keys.just_pressed(KeyCode::F1))
        && weekly.offers.is_none()
    {
        actions.write(SessionAction::OpenGuide);
        return;
    }
    if weekly.offers.is_some() && !matches!(state.get(), GameState::Upgrade | GameState::Menu) {
        return;
    }
    let action = if *state.get() == GameState::Upgrade
        && (keys.just_pressed(KeyCode::Digit1) || keys.just_pressed(KeyCode::Digit2))
    {
        Some(SessionAction::ChooseUpgrade(
            if keys.just_pressed(KeyCode::Digit1) {
                0
            } else {
                1
            },
        ))
    } else if matches!(state.get(), GameState::Playing | GameState::Paused)
        && keys.just_pressed(KeyCode::KeyI)
    {
        Some(SessionAction::PlaceInterchange)
    } else if matches!(state.get(), GameState::Playing | GameState::Paused)
        && keys.just_pressed(KeyCode::KeyL)
    {
        Some(SessionAction::DeployTrain)
    } else if matches!(state.get(), GameState::Playing | GameState::Paused)
        && keys.just_pressed(KeyCode::KeyC)
    {
        Some(SessionAction::AttachCarriage)
    } else if matches!(state.get(), GameState::Playing | GameState::Paused)
        && keys.just_pressed(KeyCode::KeyX)
    {
        Some(SessionAction::RecallTrain)
    } else if keys.just_pressed(KeyCode::Enter) {
        Some(match state.get() {
            GameState::Menu => match menu_screen {
                MenuScreen::Daily => SessionAction::StartDaily,
                MenuScreen::Options => SessionAction::CloseOptions,
                MenuScreen::Modes => SessionAction::ShowCities,
                MenuScreen::Home if status.started && result.station.is_none() => {
                    SessionAction::Resume
                }
                MenuScreen::Home | MenuScreen::Cities => SessionAction::NewGame,
            },
            GameState::GameOver => SessionAction::RestartCurrent,
            GameState::Paused => SessionAction::Resume,
            GameState::Playing => SessionAction::Pause,
            GameState::Upgrade => SessionAction::ChooseUpgrade(0),
            GameState::Guide => SessionAction::CloseGuide,
            GameState::Statistics => SessionAction::CloseStatistics,
            GameState::Photo => SessionAction::TakePhoto,
        })
    } else if keys.just_pressed(KeyCode::Space) {
        match state.get() {
            GameState::Playing => Some(SessionAction::Pause),
            GameState::Paused => Some(SessionAction::Resume),
            _ => None,
        }
    } else if keys.just_pressed(KeyCode::Escape)
        && pointer.draft.is_none()
        && !pointer.highlight_line
        && pointer.tool == MapTool::Routes
        && vehicle_drag.drag.is_none()
        && editor.tool == crate::game::creative::EditorTool::Routes
    {
        match state.get() {
            GameState::Playing => Some(SessionAction::Pause),
            GameState::Paused => Some(SessionAction::Resume),
            GameState::GameOver => Some(SessionAction::Menu),
            _ => None,
        }
    } else if keys.just_pressed(KeyCode::KeyR)
        && matches!(state.get(), GameState::Paused | GameState::GameOver)
    {
        Some(SessionAction::RestartCurrent)
    } else if keys.just_pressed(KeyCode::Tab)
        && matches!(state.get(), GameState::Playing | GameState::Paused)
    {
        Some(SessionAction::ToggleSpeed)
    } else {
        None
    };
    if let Some(action) = action {
        actions.write(action);
    }
}

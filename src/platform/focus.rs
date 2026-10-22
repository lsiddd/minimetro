//! Desktop focus policy: losing focus pauses; regaining it never resumes a run.
use crate::{
    application::session::{SessionAction, SessionActionsSet},
    game::state::{GameResult, GameState},
};
use bevy::{prelude::*, window::PrimaryWindow};
pub struct FocusPausePlugin;
impl Plugin for FocusPausePlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Update, pause.before(SessionActionsSet));
    }
}
fn pause(
    window: Option<Single<&Window, With<PrimaryWindow>>>,
    state: Res<State<GameState>>,
    result: Res<GameResult>,
    weekly: Res<crate::game::progression::WeeklyProgress>,
    mut actions: MessageWriter<SessionAction>,
) {
    if window.is_some_and(|window| !window.focused)
        && *state.get() == GameState::Playing
        && result.station.is_none()
        && weekly.offers.is_none()
    {
        actions.write(SessionAction::Pause);
    }
}

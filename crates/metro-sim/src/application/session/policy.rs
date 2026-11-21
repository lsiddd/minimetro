//! Modal command policy, evaluated again for every action in a batch.
use super::SessionAction;
use crate::game::state::GameState;

pub(super) fn allowed(action: SessionAction, state: GameState, upgrading: bool) -> bool {
    use SessionAction::*;
    if state == GameState::Photo {
        return false;
    }
    if upgrading
        && !matches!(
            action,
            ChooseUpgrade(_)
                | AcknowledgeLocomotive
                | Resume
                | NewGame
                | RestartCurrent
                | ToggleAudio
                | ToggleNight
                | ToggleLineColors
        )
    {
        return false;
    }
    match state {
        GameState::Statistics => matches!(
            action,
            CloseStatistics
                | NextStatistic
                | PreviousStatistic
                | ToggleStatistic(_)
                | ToggleAudio
                | ToggleNight
                | ToggleLineColors
        ),
        GameState::Guide => matches!(
            action,
            CloseGuide | GuidePage(_) | ToggleAudio | ToggleNight | ToggleLineColors
        ),
        _ => true,
    }
}

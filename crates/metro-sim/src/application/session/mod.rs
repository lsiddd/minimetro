//! Ordered application commands, independent of input devices and rendering.
use crate::{
    application::{
        guide::Guide,
        settings::{Appearance, AudioSettings, UserPreferences},
        statistics::StatisticsView,
    },
    game::{GameResourcesPlugin, progression::WeeklyProgress, state::GameState},
};
mod control;
pub mod daily;
mod navigation;
mod policy;
mod reset;
mod tools;

use bevy::{ecs::message::MessageCursor, prelude::*};

#[derive(Message, Component, Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionAction {
    NewGame,
    RestartCurrent,
    ShowHome,
    ShowCities,
    ShowModes,
    ShowDaily,
    SelectMode(crate::game::modes::GameMode),
    OpenOptions,
    CloseOptions,
    StartDaily,
    AcknowledgeLocomotive,
    RecoverPersistence,
    CycleLanguage,
    CycleAudioMode,
    PreviousAudioMode,
    VolumeDown,
    VolumeUp,
    ToggleTransitions,
    ToggleVibration,
    NextMap,
    PreviousMap,
    NextMode,
    ContinueEndless,
    ContinueCreative,
    Resume,
    Pause,
    Menu,
    ToggleSpeed,
    ToggleAudio,
    ToggleNight,
    TakePhoto,
    ExportTimelapse,
    ToggleLineColors,
    OpenGuide,
    OpenStatistics,
    CloseStatistics,
    NextStatistic,
    PreviousStatistic,
    ToggleStatistic(crate::game::statistics::GraphMetric),
    CloseGuide,
    GuidePage(bool),
    ChooseUpgrade(usize),
    DeployTrain,
    AttachCarriage,
    RecallTrain,
    PlaceInterchange,
    CreativeTool,
    CreativeShape,
    CreativeDemand,
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuScreen {
    #[default]
    Home,
    Cities,
    Modes,
    Options,
    Daily,
}
#[derive(Resource, Default, Debug)]
pub struct MenuFlow {
    pub screen: MenuScreen,
    pub return_to: GameState,
}
/// Explicit adapter request. Both preference and session stores archive their
/// protected files before allowing replacement.
#[derive(Event)]
pub struct RecoverPersistence;
#[derive(Resource, Default, Debug)]
pub struct PersistenceRecovery {
    pub session: bool,
    pub preferences: bool,
}

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SessionActionsSet;

/// Media adapters receive only requests accepted in their place in the action batch.
#[derive(Message)]
pub struct MediaRequest(pub SessionAction);

/// A new session has reset the simulation. Adapters may discard transient history.
#[derive(Event)]
pub struct SessionReset;

/// Requests for transient interaction state; an adapter may handle these headlessly.
#[derive(Event, Clone, Copy)]
pub enum InteractionRequest {
    Reset,
    LeaveMap,
    Pause,
    UpgradeChosen,
    CreativeTool,
    PlaceInterchange,
}

#[derive(Resource, Default)]
struct Requests(MessageCursor<SessionAction>);

pub struct SessionPlugin;
impl Plugin for SessionPlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<GameResourcesPlugin>() {
            app.add_plugins(GameResourcesPlugin);
        }
        super::configure_session(app);
        app.add_message::<SessionAction>()
            .add_message::<MediaRequest>()
            .init_resource::<Requests>()
            .init_resource::<Guide>()
            .init_resource::<StatisticsView>()
            .init_resource::<Appearance>()
            .init_resource::<AudioSettings>()
            .init_resource::<UserPreferences>()
            .init_resource::<MenuFlow>()
            .init_resource::<PersistenceRecovery>()
            .init_resource::<crate::game::records::ScoreScope>()
            .init_resource::<crate::game::records::AchievementProgress>()
            .init_resource::<daily::DailyChallenge>()
            .add_observer(reset::reset_session)
            .add_observer(control::control_session)
            .add_observer(control::continue_endless)
            .add_observer(control::continue_creative)
            .add_observer(navigation::navigate)
            .add_observer(navigation::menu_flow)
            .add_systems(PostUpdate, daily::track)
            .add_observer(navigation::select)
            .add_observer(tools::settings)
            .add_observer(tools::creative)
            .add_observer(tools::fleet)
            .add_observer(tools::upgrade)
            .add_systems(Update, dispatch.in_set(SessionActionsSet));
    }
}

pub(super) fn dispatch(world: &mut World) {
    let actions = world.resource_scope(|world, mut cursor: Mut<Requests>| {
        cursor
            .0
            .read(world.resource::<Messages<SessionAction>>())
            .copied()
            .collect::<Vec<_>>()
    });
    let mut restarted = false;
    for action in actions {
        let state = crate::game::state::command_state(
            world.resource::<State<GameState>>(),
            world.resource::<NextState<GameState>>(),
        );
        if !policy::allowed(
            action,
            state,
            world.resource::<WeeklyProgress>().offers.is_some(),
        ) {
            continue;
        }
        // Include pending transitions so every action sees the preceding action's
        // changes without running state entry/exit schedules in the middle of Update.
        match action {
            SessionAction::NewGame if !restarted => {
                restarted = true;
                world.trigger(reset::ResetSession::StartSelected);
            }
            SessionAction::RestartCurrent
                if !restarted && matches!(state, GameState::Paused | GameState::GameOver) =>
            {
                restarted = true;
                world.trigger(reset::ResetSession::RestartCurrent);
            }
            SessionAction::Pause
            | SessionAction::Resume
            | SessionAction::Menu
            | SessionAction::ToggleSpeed => world.trigger(control::Control(action)),
            SessionAction::ContinueCreative => world.trigger(control::ContinueCreative),
            SessionAction::ContinueEndless => world.trigger(control::ContinueEndless),
            SessionAction::ShowHome
            | SessionAction::ShowCities
            | SessionAction::ShowModes
            | SessionAction::ShowDaily
            | SessionAction::OpenOptions
            | SessionAction::CloseOptions => world.trigger(navigation::MenuNavigation(action)),
            SessionAction::StartDaily if !restarted => {
                restarted = true;
                world.trigger(reset::ResetSession::StartDaily);
            }
            SessionAction::AcknowledgeLocomotive if state == GameState::Upgrade => {
                acknowledge_locomotive(world);
            }
            SessionAction::RecoverPersistence => world.trigger(RecoverPersistence),
            SessionAction::CycleLanguage
            | SessionAction::CycleAudioMode
            | SessionAction::PreviousAudioMode
            | SessionAction::VolumeDown
            | SessionAction::VolumeUp
            | SessionAction::ToggleTransitions
            | SessionAction::ToggleVibration
            | SessionAction::ToggleAudio
            | SessionAction::ToggleNight
            | SessionAction::ToggleLineColors => world.trigger(tools::Settings(action)),
            SessionAction::NextMap
            | SessionAction::PreviousMap
            | SessionAction::NextMode
            | SessionAction::SelectMode(_) => world.trigger(navigation::Selection(action)),
            SessionAction::OpenGuide
            | SessionAction::CloseGuide
            | SessionAction::GuidePage(_)
            | SessionAction::OpenStatistics
            | SessionAction::CloseStatistics
            | SessionAction::NextStatistic
            | SessionAction::PreviousStatistic
            | SessionAction::ToggleStatistic(_) => world.trigger(navigation::Navigation(action)),
            SessionAction::CreativeTool
            | SessionAction::CreativeShape
            | SessionAction::CreativeDemand => world.trigger(tools::Creative(action)),
            SessionAction::DeployTrain
            | SessionAction::AttachCarriage
            | SessionAction::RecallTrain => world.trigger(tools::FleetAction(action)),
            SessionAction::ChooseUpgrade(index) => world.trigger(tools::UpgradeChoice(index)),
            SessionAction::PlaceInterchange
                if matches!(state, GameState::Playing | GameState::Paused) =>
            {
                world.trigger(InteractionRequest::PlaceInterchange)
            }
            SessionAction::TakePhoto | SessionAction::ExportTimelapse
                if matches!(
                    state,
                    GameState::Playing | GameState::Paused | GameState::GameOver
                ) =>
            {
                world.write_message(MediaRequest(action));
            }
            _ => {}
        }
    }
}

/// Advance the single-button receipt without advancing game time or selecting equipment.
pub fn acknowledge_locomotive(world: &mut World) -> bool {
    let mut weekly = world.resource_mut::<WeeklyProgress>();
    if weekly.locomotive_pending && weekly.offers.is_some() {
        weekly.locomotive_pending = false;
        return true;
    }
    false
}

//! Small handlers for settings, creative tools, stock commands and upgrades.
use super::{InteractionRequest, SessionAction};
use crate::{
    application::settings::{Appearance, AudioMode, AudioSettings, Language, UserPreferences},
    game::{
        creative::CreativeEditor,
        fleet::{Fleet, FleetCommand},
        interchanges::InterchangeStock,
        modes::{GameMode, ModeSelection},
        network::Network,
        passengers::PassengerDemand,
        progression::WeeklyProgress,
        state::GameState,
        stations::Shape,
        terrain::TunnelBudget,
    },
};
use bevy::prelude::*;

#[derive(Event)]
pub(super) struct Settings(pub SessionAction);
#[derive(Event)]
pub(super) struct Creative(pub SessionAction);
#[derive(Event)]
pub(super) struct FleetAction(pub SessionAction);
#[derive(Event)]
pub(super) struct UpgradeChoice(pub usize);

pub(super) fn settings(
    event: On<Settings>,
    mut audio: ResMut<AudioSettings>,
    mut appearance: ResMut<Appearance>,
    mut preferences: ResMut<UserPreferences>,
) {
    match event.0 {
        SessionAction::ToggleAudio => {
            audio.enabled = !audio.enabled;
            if audio.enabled && audio.mode == AudioMode::Silent {
                audio.mode = AudioMode::Music;
            }
        }
        SessionAction::CycleAudioMode => {
            audio.mode = audio.mode.next();
            audio.enabled = audio.mode != AudioMode::Silent;
        }
        SessionAction::PreviousAudioMode => {
            audio.mode = audio.mode.next().next();
            audio.enabled = audio.mode != AudioMode::Silent;
        }
        SessionAction::VolumeDown => audio.volume = (audio.gain() - 0.1).max(0.),
        SessionAction::VolumeUp => audio.volume = (audio.gain() + 0.1).min(1.),
        SessionAction::CycleLanguage => {
            preferences.language = match preferences.language {
                Language::Portuguese => Language::English,
                Language::English => Language::Portuguese,
            }
        }
        SessionAction::ToggleTransitions => {
            preferences.reduced_motion = !preferences.reduced_motion
        }
        SessionAction::ToggleVibration => preferences.vibration = !preferences.vibration,
        SessionAction::ToggleNight => appearance.night = !appearance.night,
        SessionAction::ToggleLineColors => {
            appearance.alternative_lines = !appearance.alternative_lines
        }
        _ => {}
    }
}

pub(super) fn creative(
    event: On<Creative>,
    state: crate::game::state::CommandState,
    mode: Res<ModeSelection>,
    mut editor: ResMut<CreativeEditor>,
    mut demand: ResMut<PassengerDemand>,
    mut commands: Commands,
) {
    if mode.active != GameMode::Creative
        || !matches!(state.get(), GameState::Playing | GameState::Paused)
    {
        return;
    }
    match event.0 {
        SessionAction::CreativeTool => editor.tool = editor.tool.next(),
        SessionAction::CreativeShape => {
            let index = Shape::ALL
                .iter()
                .position(|shape| *shape == editor.shape)
                .unwrap();
            editor.shape = Shape::ALL[(index + 1) % Shape::ALL.len()];
        }
        _ => demand.enabled = !demand.enabled,
    }
    editor.notice.clear();
    commands.trigger(InteractionRequest::CreativeTool);
}

pub(super) fn fleet(
    event: On<FleetAction>,
    state: crate::game::state::CommandState,
    network: Res<Network>,
    mut requests: MessageWriter<FleetCommand>,
) {
    if !matches!(state.get(), GameState::Playing | GameState::Paused) {
        return;
    }
    requests.write(match event.0 {
        SessionAction::DeployTrain => FleetCommand::Deploy(network.selected),
        SessionAction::AttachCarriage => FleetCommand::Attach(network.selected),
        _ => FleetCommand::Recall(network.selected),
    });
}

pub(super) fn upgrade(
    event: On<UpgradeChoice>,
    state: Res<State<GameState>>,
    mut weekly: ResMut<WeeklyProgress>,
    maps: Res<crate::game::maps::MapSelection>,
    grants: (
        ResMut<Fleet>,
        ResMut<Network>,
        ResMut<TunnelBudget>,
        ResMut<InterchangeStock>,
    ),
    mut next: ResMut<NextState<GameState>>,
    mut commands: Commands,
) {
    let (mut fleet, mut network, mut tunnels, mut interchanges) = grants;
    if crate::game::state::command_state(&state, &next) == GameState::Upgrade
        && weekly.choose_for_city(
            event.0,
            &mut fleet,
            &mut network,
            &mut tunnels,
            &mut interchanges,
            maps.active,
        )
    {
        commands.trigger(InteractionRequest::UpgradeChosen);
        next.set(if weekly.offers.is_some() {
            GameState::Upgrade
        } else {
            GameState::Playing
        });
    }
}

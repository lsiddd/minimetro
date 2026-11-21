//! ECS sound score and bounded Rodio playback, with a headless-testable score plugin.
use crate::{
    application::{
        audio::{
            AudioCue, AudioProfile, AudioScoreSet, AudioTelemetry, InteractionCue, SoundQueue,
        },
        settings::{AudioMode, AudioSettings},
    },
    game::{
        network::Network,
        passengers::{PassengerEventKind, PassengerServiceEvent, PassengerStats},
        simulation::TrainArrived,
        state::{GameClock, GameState},
        stations::Station,
    },
};
use bevy::{ecs::system::SystemParam, prelude::*};
#[derive(Resource)]
struct Score {
    state: Option<GameState>,
    delivered: u64,
    clock: f64,
    beat: u64,
    cooldowns: [f64; 7],
}
impl Default for Score {
    fn default() -> Self {
        Self {
            state: None,
            delivered: 0,
            clock: 0.,
            beat: 0,
            cooldowns: [-100.; 7],
        }
    }
}
pub struct AudioScorePlugin;
impl Plugin for AudioScorePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<AudioSettings>()
            .init_resource::<AudioTelemetry>()
            .init_resource::<SoundQueue>()
            .init_resource::<Score>()
            .add_message::<TrainArrived>()
            .add_message::<PassengerServiceEvent>()
            .add_message::<InteractionCue>()
            .add_message::<crate::application::session::SessionAction>()
            .add_systems(PostUpdate, collect.in_set(AudioScoreSet));
    }
}
#[derive(SystemParam)]
struct ScoreScene<'w, 's> {
    settings: Res<'w, AudioSettings>,
    state: Res<'w, State<GameState>>,
    clock: Res<'w, GameClock>,
    real: Res<'w, Time<Real>>,
    stats: Res<'w, PassengerStats>,
    network: Res<'w, Network>,
    stations: Query<'w, 's, &'static Station, Added<Station>>,
    trains: Query<'w, 's, &'static crate::game::simulation::Train>,
    arrivals: MessageReader<'w, 's, TrainArrived>,
    service: MessageReader<'w, 's, PassengerServiceEvent>,
    actions: MessageReader<'w, 's, crate::application::session::SessionAction>,
    maps: Option<Res<'w, crate::game::maps::MapSelection>>,
    interaction: MessageReader<'w, 's, InteractionCue>,
}
fn collect(mut score: ResMut<Score>, mut queue: ResMut<SoundQueue>, mut scene: ScoreScene) {
    queue.cues.clear();
    queue.profile = if scene
        .maps
        .as_ref()
        .is_some_and(|m| m.active == crate::game::maps::CityMap::London)
    {
        AudioProfile::London
    } else {
        AudioProfile::Generic
    };
    let state = *scene.state.get();
    let changed = score.state != Some(state);
    let restarted = scene.clock.elapsed < score.clock || scene.stats.delivered < score.delivered;
    queue.reset = changed || restarted || scene.settings.is_changed();
    if changed || restarted {
        score.cooldowns = [-100.; 7];
    }
    // Always consume messages and counters, including while muted or in a menu.
    let arrivals = scene
        .arrivals
        .read()
        .map(|arrival| arrival.train)
        .collect::<Vec<_>>();
    let interaction = scene
        .interaction
        .read()
        .map(|cue| cue.0)
        .collect::<Vec<_>>();
    let service = scene.service.read().copied().collect::<Vec<_>>();
    let actions = scene.actions.read().copied().collect::<Vec<_>>();
    if scene.settings.enabled && scene.settings.mode != AudioMode::Silent {
        if matches!(state, GameState::Playing | GameState::Paused) {
            queue.cues.extend(interaction);
        }
        if state == GameState::Playing {
            for station in scene.stations.iter().take(2) {
                queue.cues.push(AudioCue::Station(station.shape));
            }
            for entity in arrivals {
                if let Ok(train) = scene.trains.get(entity) {
                    let line = train.line;
                    if line < 7 && scene.real.elapsed_secs_f64() - score.cooldowns[line] >= 0.18 {
                        queue.cues.push(AudioCue::Train(line));
                        score.cooldowns[line] = scene.real.elapsed_secs_f64();
                    }
                }
            }
            for event in service {
                match event.kind {
                    PassengerEventKind::Delivered => {
                        queue.cues.push(AudioCue::Delivery(event.line))
                    }
                    PassengerEventKind::Boarded => queue.cues.push(AudioCue::Boarding(event.line)),
                    PassengerEventKind::Transferred => {}
                }
            }
            for action in actions {
                use crate::application::session::SessionAction;
                match action {
                    SessionAction::DeployTrain | SessionAction::AttachCarriage => {
                        queue.cues.push(AudioCue::Allocate)
                    }
                    SessionAction::ToggleSpeed => queue.cues.push(AudioCue::Speed),
                    _ => {}
                }
            }
            let beat = (scene.clock.elapsed / queue.profile.pulse_seconds()) as u64;
            if beat != score.beat && !queue.reset && scene.settings.mode == AudioMode::Music {
                let active = scene
                    .network
                    .lines
                    .iter()
                    .enumerate()
                    .take(scene.network.unlocked)
                    .filter(|(_, line)| line.stops.len() >= 2)
                    .map(|(index, _)| index)
                    .collect::<Vec<_>>();
                if !active.is_empty() {
                    queue
                        .cues
                        .push(AudioCue::Pulse(active[beat as usize % active.len()]));
                }
            }
            score.beat = beat;
        } else if changed && state == GameState::Upgrade {
            queue.cues.push(AudioCue::Upgrade);
        } else if changed && state == GameState::GameOver {
            queue.cues.push(AudioCue::Defeat);
        }
    }
    score.state = Some(state);
    score.delivered = scene.stats.delivered;
    score.clock = scene.clock.elapsed;
}

#[cfg(test)]
mod tests;

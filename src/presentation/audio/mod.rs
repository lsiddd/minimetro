//! ECS sound score and bounded Rodio playback, with a headless-testable score plugin.
use crate::{
    application::{
        audio::{AudioCue, AudioScoreSet, AudioTelemetry, SoundQueue},
        settings::AudioSettings,
    },
    game::{
        network::Network,
        passengers::PassengerStats,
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
    clock: f32,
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
}
fn collect(mut score: ResMut<Score>, mut queue: ResMut<SoundQueue>, mut scene: ScoreScene) {
    queue.cues.clear();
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
    if scene.settings.enabled {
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
            if scene.stats.delivered > score.delivered && !restarted {
                queue
                    .cues
                    .push(AudioCue::Delivery((scene.stats.delivered % 7) as usize));
            }
            let beat = (scene.clock.elapsed / 0.75) as u64;
            if beat != score.beat && !queue.reset {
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

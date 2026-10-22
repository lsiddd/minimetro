//! ECS sound score and bounded Rodio playback, with a headless-testable score plugin.
use crate::{
    network::Network,
    passengers::PassengerStats,
    simulation::TrainArrived,
    state::{GameClock, GameState},
    stations::{Shape, Station},
};
use bevy::{ecs::system::SystemParam, prelude::*};
use rodio::{DeviceSinkBuilder, MixerDeviceSink, Player, buffer::SamplesBuffer};
use std::{collections::HashMap, num::NonZero};
pub const MAX_VOICES: usize = 12;
#[derive(Resource, Debug)]
pub struct AudioSettings {
    pub enabled: bool,
    pub volume: f32,
}
impl Default for AudioSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            volume: 0.55,
        }
    }
}
impl AudioSettings {
    fn gain(&self) -> f32 {
        if self.volume.is_finite() {
            self.volume.clamp(0., 1.)
        } else {
            0.
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AudioCue {
    Station(Shape),
    Train(usize),
    Delivery(usize),
    Pulse(usize),
    Upgrade,
    Defeat,
}
#[derive(Resource, Default, Debug)]
pub struct AudioTelemetry {
    pub device_available: bool,
    pub submitted: u64,
    pub active_voices: usize,
    pub evicted: u64,
}
#[derive(Resource, Default)]
pub struct SoundQueue {
    pub cues: Vec<AudioCue>,
    pub reset: bool,
}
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
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AudioScoreSet;
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AudioPlaybackSet;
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
pub struct GameAudioPlugin;
impl Plugin for GameAudioPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(AudioScorePlugin)
            .add_systems(Startup, open_device)
            .add_systems(
                PostUpdate,
                play.after(AudioScoreSet).in_set(AudioPlaybackSet),
            );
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
    trains: Query<'w, 's, &'static crate::simulation::Train>,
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
struct Output {
    voices: Vec<Player>,
    bank: HashMap<AudioCue, SamplesBuffer>,
    device: Option<MixerDeviceSink>,
}
fn open_device(world: &mut World) {
    let device = match DeviceSinkBuilder::open_default_sink() {
        Ok(mut device) => {
            device.log_on_drop(false);
            Some(device)
        }
        Err(error) => {
            warn!("Audio output unavailable: {error}");
            None
        }
    };
    world.resource_mut::<AudioTelemetry>().device_available = device.is_some();
    world.insert_non_send(Output {
        voices: Vec::new(),
        bank: HashMap::new(),
        device,
    });
}
fn play(
    mut output: NonSendMut<Output>,
    mut queue: ResMut<SoundQueue>,
    settings: Res<AudioSettings>,
    mut telemetry: ResMut<AudioTelemetry>,
) {
    if queue.reset || !settings.enabled {
        for voice in output.voices.drain(..) {
            voice.stop();
        }
    }
    output.voices.retain(|voice| !voice.empty());
    if output.device.is_some() && settings.enabled {
        for cue in queue.cues.drain(..) {
            if output.voices.len() >= MAX_VOICES {
                output.voices.remove(0).stop();
                telemetry.evicted += 1;
            }
            let source = output
                .bank
                .entry(cue)
                .or_insert_with(|| {
                    SamplesBuffer::new(
                        NonZero::new(2).unwrap(),
                        NonZero::new(crate::synth::SAMPLE_RATE).unwrap(),
                        crate::synth::render(cue),
                    )
                })
                .clone();
            let player = Player::connect_new(output.device.as_ref().unwrap().mixer());
            player.set_volume(settings.gain());
            player.append(source);
            output.voices.push(player);
            telemetry.submitted += 1;
        }
    }
    queue.cues.clear();
    telemetry.active_voices = output.voices.len();
}

#[cfg(test)]
#[path = "audio_tests.rs"]
mod tests;

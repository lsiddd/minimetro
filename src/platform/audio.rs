//! Bounded Rodio device playback. The score can run without this plugin.
use crate::application::{
    audio::{AudioCue, AudioPlaybackSet, AudioProfile, AudioScoreSet, AudioTelemetry, SoundQueue},
    settings::AudioSettings,
};
use bevy::prelude::*;
use rodio::{DeviceSinkBuilder, MixerDeviceSink, Player, buffer::SamplesBuffer};
use std::{collections::HashMap, num::NonZero};

pub const MAX_VOICES: usize = 12;

pub struct AudioPlaybackPlugin;
impl Plugin for AudioPlaybackPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<AudioSettings>()
            .init_resource::<AudioTelemetry>()
            .init_resource::<SoundQueue>()
            .add_systems(Startup, open_device)
            .add_systems(
                PostUpdate,
                play.after(AudioScoreSet).in_set(AudioPlaybackSet),
            );
    }
}

pub(crate) struct Output {
    pub(crate) voices: Vec<Player>,
    pub(crate) bank: HashMap<(AudioProfile, AudioCue), SamplesBuffer>,
    pub(crate) device: Option<MixerDeviceSink>,
}
fn open_device(world: &mut World) {
    // Virtual display test hosts must never open the user's sound device.
    let device = if std::env::var_os("MINIMETRO_DISABLE_AUDIO").is_some() {
        None
    } else {
        match DeviceSinkBuilder::open_default_sink() {
            Ok(mut device) => {
                device.log_on_drop(false);
                Some(device)
            }
            Err(error) => {
                warn!("Audio output unavailable: {error}");
                None
            }
        }
    };
    world.resource_mut::<AudioTelemetry>().device_available = device.is_some();
    world.insert_non_send(Output {
        voices: Vec::new(),
        bank: HashMap::new(),
        device,
    });
}
pub(crate) fn play(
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
        let profile = queue.profile;
        for cue in queue.cues.drain(..) {
            if output.voices.len() >= MAX_VOICES {
                output.voices.remove(0).stop();
                telemetry.evicted += 1;
            }
            let source = output
                .bank
                .entry((profile, cue))
                .or_insert_with(|| {
                    SamplesBuffer::new(
                        NonZero::new(2).unwrap(),
                        NonZero::new(crate::platform::synth::SAMPLE_RATE).unwrap(),
                        crate::platform::synth::render_for(cue, profile),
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

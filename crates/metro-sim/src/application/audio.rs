//! Sound cues and telemetry exchanged between score and playback adapters.
use crate::game::stations::Shape;
use bevy::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AudioCue {
    Station(Shape),
    Train(usize),
    Delivery(usize),
    Boarding(usize),
    Draw,
    Cancel,
    Allocate,
    Speed,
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
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AudioProfile {
    #[default]
    Generic,
    London,
}
impl AudioProfile {
    pub fn pulse_seconds(self) -> f64 {
        match self {
            Self::London => crate::game::state::DAY_SECONDS / 24.,
            Self::Generic => 0.75,
        }
    }
}
#[derive(Resource, Default)]
pub struct SoundQueue {
    pub cues: Vec<AudioCue>,
    pub reset: bool,
    pub profile: AudioProfile,
}
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AudioScoreSet;
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AudioPlaybackSet;

#[derive(Message, Debug, Clone, Copy)]
pub struct InteractionCue(pub AudioCue);

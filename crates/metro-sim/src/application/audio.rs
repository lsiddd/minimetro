//! Sound cues and telemetry exchanged between score and playback adapters.
use crate::game::stations::Shape;
use bevy::prelude::*;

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
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AudioScoreSet;
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AudioPlaybackSet;

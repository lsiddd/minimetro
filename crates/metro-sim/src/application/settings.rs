//! User configuration, shared by session actions and desktop adapters.
use bevy::prelude::*;

#[derive(Resource, Debug)]
pub struct AudioSettings {
    pub mode: AudioMode,
    pub enabled: bool,
    pub volume: f32,
}
impl Default for AudioSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            mode: AudioMode::Music,
            volume: 0.55,
        }
    }
}
impl AudioSettings {
    pub fn gain(&self) -> f32 {
        if self.volume.is_finite() {
            self.volume.clamp(0., 1.)
        } else {
            0.
        }
    }
}
#[derive(Resource, Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct Appearance {
    pub night: bool,
    pub alternative_lines: bool,
}

/// Audio mode and gain are independent: muting never loses the chosen level.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioMode {
    #[default]
    Music,
    Minimal,
    Silent,
}
impl AudioMode {
    pub fn next(self) -> Self {
        match self {
            Self::Music => Self::Minimal,
            Self::Minimal => Self::Silent,
            Self::Silent => Self::Music,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Music => "MÚSICA",
            Self::Minimal => "MÍNIMO",
            Self::Silent => "SILENCIOSO",
        }
    }
}
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum Language {
    #[default]
    Portuguese,
    English,
}
impl Language {
    pub fn text(self, portuguese: &'static str, english: &'static str) -> &'static str {
        match self {
            Self::Portuguese => portuguese,
            Self::English => english,
        }
    }
    pub fn name(self) -> &'static str {
        self.text("PORTUGUÊS", "ENGLISH")
    }
}
#[derive(Resource, Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct UserPreferences {
    pub language: Language,
    pub reduced_motion: bool,
    /// Stored for a mobile haptics adapter; desktop has no vibration device.
    pub vibration: bool,
}

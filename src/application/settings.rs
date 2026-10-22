//! User configuration, shared by session actions and desktop adapters.
use bevy::prelude::*;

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
    pub(crate) fn gain(&self) -> f32 {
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

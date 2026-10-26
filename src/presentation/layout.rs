//! Shared coordinate rules for map controls.
use bevy::prelude::*;

pub fn palette_position(index: usize, count: usize) -> Vec2 {
    Vec2::new(
        40. + (index as f32 - (count as f32 - 1.0) * 0.5) * 46.0,
        -325.0,
    )
}

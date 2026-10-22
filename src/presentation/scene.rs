//! Shared scene markers; camera consumers do not depend on renderer implementation.
use bevy::prelude::*;

#[derive(Component)]
pub struct MapCamera;

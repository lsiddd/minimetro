//! Map camera geometry shared by drawing, input and public observations.
use bevy::prelude::*;

#[derive(Component)]
pub struct MapCamera;

/// Bevy's window coordinates include the origin of a custom camera viewport.
pub(crate) fn map_cursor(
    window: &Window,
    camera: &Camera,
    global: &GlobalTransform,
) -> Option<Vec2> {
    let cursor = window.cursor_position()?;
    let viewport = camera.logical_viewport_rect()?;
    if !viewport.contains(cursor) {
        return None;
    }
    camera.viewport_to_world_2d(global, cursor).ok()
}

/// Logical viewport and its top-left and bottom-right corners in map coordinates.
pub(crate) fn visible_map(camera: &Camera, global: &GlobalTransform) -> Option<(Rect, Vec2, Vec2)> {
    let viewport = camera.logical_viewport_rect()?;
    if viewport.is_empty() {
        return None;
    }
    Some((
        viewport,
        camera.viewport_to_world_2d(global, viewport.min).ok()?,
        camera.viewport_to_world_2d(global, viewport.max).ok()?,
    ))
}

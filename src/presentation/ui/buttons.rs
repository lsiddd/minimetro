//! Hover and click adapter; emits application commands.
use super::*;
use crate::presentation::interaction::{Buttons, button_at};

pub(super) fn buttons(
    camera: Single<(&Camera, &GlobalTransform), With<MapCamera>>,
    window: Single<&Window>,
    mouse: Res<ButtonInput<MouseButton>>,
    assets: Res<UiAssets>,
    areas: HoverAreas,
    mut fills: Query<(&ChildOf, &mut MeshMaterial2d<ColorMaterial>), With<ButtonFill>>,
    feedback: (MessageWriter<SessionAction>, ResMut<HoverHint>),
) {
    let (mut actions, mut hint) = feedback;
    let (buttons, tooltips) = areas;
    let (camera, global) = *camera;
    let pointer = window
        .cursor_position()
        .and_then(|p| camera.viewport_to_world_2d(global, p).ok());
    let minimum = crate::presentation::input::world_units_per_pixel(camera, global);
    let hovered = pointer.and_then(|p| button_at(&buttons, p, minimum));
    let mut hovered_hint = hovered.and_then(|(_, action)| stock_icons::hint(action));
    for (parent, mut material) in &mut fills {
        let fill = if hovered.is_some_and(|(entity, _)| entity == parent.parent()) {
            &assets.hover
        } else {
            &assets.background
        };
        if material.0 != *fill {
            material.0 = fill.clone();
        }
    }
    if let Some((_, action)) = hovered
        && mouse.just_pressed(MouseButton::Left)
        && !matches!(
            action,
            SessionAction::DeployTrain | SessionAction::AttachCarriage
        )
    {
        actions.write(action);
    }
    for (tooltip, transform) in &tooltips {
        if pointer.is_some_and(|p| tooltip.contains(transform, p)) {
            hovered_hint = Some(tooltip.text);
        }
    }
    if hint.0 != hovered_hint {
        hint.0 = hovered_hint;
    }
}

type HoverAreas<'w, 's> = (
    Buttons<'w, 's>,
    Query<'w, 's, (&'static UiHover, &'static GlobalTransform)>,
);

//! Hover and click adapter; emits application commands.
use super::*;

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
    let mut hovered_hint = None;
    for (entity, button, transform) in &buttons {
        let hovered = pointer.is_some_and(|p| button.contains_minimum(transform, p, minimum));
        if hovered {
            hovered_hint = stock_icons::hint(button.action);
        }
        for (parent, mut material) in &mut fills {
            if parent.parent() == entity {
                material.0 = if hovered {
                    assets.hover.clone()
                } else {
                    assets.background.clone()
                };
            }
        }
        if hovered
            && mouse.just_pressed(MouseButton::Left)
            && !matches!(
                button.action,
                SessionAction::DeployTrain | SessionAction::AttachCarriage
            )
        {
            actions.write(button.action);
        }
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
    Query<'w, 's, (Entity, &'static UiButton, &'static GlobalTransform)>,
    Query<'w, 's, (&'static UiHover, &'static GlobalTransform)>,
);

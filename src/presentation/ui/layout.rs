//! Render-layer assignment and responsive coordinate placement.
use super::*;

pub(super) fn assign_layers(
    roots: Query<Entity, Added<UiRoot>>,
    children: Query<&Children>,
    mut commands: Commands,
) {
    for root in &roots {
        commands
            .entity(root)
            .insert(bevy::camera::visibility::RenderLayers::layer(1));
        for child in children.iter_descendants(root) {
            commands
                .entity(child)
                .insert(bevy::camera::visibility::RenderLayers::layer(1));
        }
    }
}
type ScreenFills<'w, 's> = Query<
    'w,
    's,
    &'static mut Transform,
    (With<ScreenFill>, Without<LayoutAnchor>, Without<UiRoot>),
>;
pub(super) fn layout_ui(
    camera: Single<(&Camera, &GlobalTransform), With<MapCamera>>,
    mut elements: Query<(&LayoutAnchor, &mut Transform)>,
    mut roots: Query<&mut Transform, (With<UiRoot>, Without<LayoutAnchor>)>,
    view: Res<crate::presentation::view::MapView>,
    state: Res<State<GameState>>,
    mut fills: ScreenFills,
) {
    let (camera, global) = *camera;
    let Some(size) = camera.logical_viewport_size() else {
        return;
    };
    let (Ok(tl), Ok(br)) = (
        camera.viewport_to_world_2d(global, Vec2::ZERO),
        camera.viewport_to_world_2d(global, size),
    ) else {
        return;
    };
    let (tl, br) = (view.to_ui(tl), view.to_ui(br));
    let pixel_scale = (br.x - tl.x) / size.x;
    for mut root in &mut roots {
        root.translation.x = view.center.x;
        root.translation.y = view.center.y;
        root.scale = Vec3::new(view.scale, view.scale, 1.);
    }
    for mut fill in &mut fills {
        fill.scale = Vec3::new(br.x - tl.x, tl.y - br.y, 1.);
    }
    // The reference pages share a centred design canvas. Scale that canvas only;
    // edge-anchored sound and appearance buttons retain their normal hit area.
    let guide_scale = if matches!(
        state.get(),
        GameState::Menu
            | GameState::Guide
            | GameState::GameOver
            | GameState::Statistics
            | GameState::Upgrade
            | GameState::Paused
    ) {
        let (width, height) = match state.get() {
            GameState::Menu => (1000., 660.),
            GameState::Upgrade => (1100., 760.),
            GameState::Paused => (900., 660.),
            GameState::Guide => (760., 540.),
            _ => (880., 540.),
        };
        ((size.x - 48.) / width)
            .min((size.y - 48.) / height)
            .clamp(0.1, 3.)
            * (br.x - tl.x)
            / size.x
    } else {
        pixel_scale
    };
    for (anchor, mut transform) in &mut elements {
        let scale = if matches!(anchor, LayoutAnchor::Fixed(_)) {
            guide_scale
        } else {
            pixel_scale
        };
        transform.scale = Vec3::new(scale, scale, 1.);
        let p = match *anchor {
            LayoutAnchor::Center(p) => (tl + br) * 0.5 + p * pixel_scale,
            LayoutAnchor::Fixed(p) => p * scale,
            LayoutAnchor::TopLeft(p) => tl + p * pixel_scale,
            LayoutAnchor::TopRight(p) => Vec2::new(br.x, tl.y) + p * pixel_scale,
            LayoutAnchor::Bottom(p) => Vec2::new((tl.x + br.x) * 0.5, br.y) + p * pixel_scale,
        };
        transform.translation.x = p.x;
        transform.translation.y = p.y;
    }
}

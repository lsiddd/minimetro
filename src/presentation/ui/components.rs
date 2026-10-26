//! Shared UI components and reusable widget construction.
use super::*;

pub(super) const INK: Color = Color::srgb(0.19, 0.21, 0.23);
pub(super) const MUTED: Color = Color::srgb(0.49, 0.50, 0.49);
#[derive(Component)]
pub(super) struct UiRoot;
#[derive(Resource, Default)]
pub(super) struct HoverHint(pub(super) Option<&'static str>);
#[derive(Component)]
pub(super) struct ButtonFill;
#[derive(Component)]
pub(super) struct FadeText;
#[derive(Component, Clone, Copy)]
pub(super) enum LayoutAnchor {
    Fixed(Vec2),
    TopLeft(Vec2),
    TopRight(Vec2),
    Bottom(Vec2),
}
#[derive(Component)]
pub(super) enum DynamicText {
    Score,
    Clock,
    Hint,
    Speed,
    Tunnels,
    Locomotives,
    Carriages,
    Interchanges,
    LineSlots,
    PhotoNotice,
}
#[derive(Component)]
pub(super) struct ClockHand;
#[derive(Component)]
pub(super) struct AgentLabel;
pub(super) fn label(
    parent: &mut ChildSpawnerCommands,
    text: impl Into<String>,
    size: f32,
    color: Color,
    anchor: LayoutAnchor,
) -> Entity {
    parent
        .spawn((
            Text2d::new(text),
            TextFont {
                font_size: bevy::text::FontSize::Px(size),
                ..default()
            },
            TextColor(color.with_alpha(0.0)),
            Transform::from_xyz(0.0, 0.0, 51.0),
            anchor,
            FadeText,
        ))
        .id()
}
pub(super) fn button(
    parent: &mut ChildSpawnerCommands,
    assets: &UiAssets,
    text: &str,
    action: SessionAction,
    anchor: LayoutAnchor,
    size: Vec2,
) {
    if stock_icons::hint(action).is_some() {
        parent
            .spawn((
                UiButton { action, size },
                anchor,
                Transform::from_xyz(0., 0., 52.),
                Visibility::default(),
            ))
            .with_children(|p| {
                p.spawn((
                    ButtonFill,
                    Mesh2d(assets.circle.clone()),
                    MeshMaterial2d(assets.background.clone()),
                    Transform::from_scale(Vec3::new(23., 23., 1.)),
                ));
                stock_icons::draw(p, assets, action);
            });
        return;
    }
    parent
        .spawn((
            UiButton { action, size },
            anchor,
            Transform::from_xyz(0.0, 0.0, 52.0),
            Visibility::default(),
        ))
        .with_children(|p| {
            p.spawn((
                ButtonFill,
                Mesh2d(assets.square.clone()),
                MeshMaterial2d(assets.background.clone()),
                Transform::from_scale(size.extend(1.0)),
            ));
            p.spawn((
                Mesh2d(assets.square.clone()),
                MeshMaterial2d(assets.ink.clone()),
                Transform::from_xyz(0.0, -size.y * 0.5, 0.1)
                    .with_scale(Vec3::new(size.x, 1.0, 1.0)),
            ));
            if stock_icons::hint(action).is_some() {
                stock_icons::draw(p, assets, action);
                return;
            }
            p.spawn((
                Text2d::new(text),
                TextFont {
                    font_size: bevy::text::FontSize::Px(if size.x < 60.0 { 13.0 } else { 16.0 }),
                    ..default()
                },
                TextColor(INK.with_alpha(0.0)),
                Transform::from_xyz(0.0, 0.0, 0.2),
                FadeText,
            ));
        });
}

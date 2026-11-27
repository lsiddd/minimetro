//! Shared UI components and reusable widget construction.
use super::*;

pub(super) const INK: ThemeRole = ThemeRole::MenuInk;
pub(super) const MUTED: ThemeRole = ThemeRole::Muted;
#[derive(Component)]
pub(super) struct UiRoot;
#[derive(Resource, Default)]
pub(super) struct HoverHint(pub(super) Option<&'static str>);
#[derive(Component)]
pub(super) struct ButtonFill;
#[derive(Component)]
pub(super) struct ScreenFill;
#[derive(Component)]
pub(super) struct FadeText;
#[derive(Component, Clone, Copy)]
pub(super) enum LayoutAnchor {
    /// Logical pixels from the viewport centre, independent of modal canvas scaling.
    Center(Vec2),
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
pub(super) struct ClockVisual;
#[derive(Component)]
pub(super) struct ClockFace;
#[derive(Component)]
pub(super) struct AgentLabel;
pub(super) fn label(
    parent: &mut ChildSpawnerCommands,
    text: impl Into<String>,
    size: f32,
    color: ThemeRole,
    anchor: LayoutAnchor,
) -> Entity {
    parent
        .spawn((
            Text2d::new(text),
            TextFont {
                font_size: bevy::text::FontSize::Px(size),
                ..default()
            },
            TextColor(color.day().with_alpha(0.0)),
            color,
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
                TextColor(INK.day().with_alpha(0.0)),
                INK,
                Transform::from_xyz(0.0, 0.0, 0.2),
                FadeText,
            ));
        });
}

pub(super) fn bold_label(
    parent: &mut ChildSpawnerCommands,
    assets: &UiAssets,
    text: impl Into<String>,
    size: f32,
    role: ThemeRole,
    anchor: LayoutAnchor,
) -> Entity {
    let entity = label(parent, text, size, role, anchor);
    parent
        .commands()
        .entity(entity)
        .insert(TextFont::from_font_size(size).with_font(assets.bold.clone()));
    entity
}
/// Filled typographic menu controls and geometric arrows share a single hit box.
pub(super) fn block_width(text: &str, size: f32) -> f32 {
    (super::text_metrics::width(text) + 0.18) * size
}
pub(super) struct BlockStyle {
    pub size: f32,
    pub selected: bool,
    pub arrow: f32,
}
pub(super) fn block_button(
    parent: &mut ChildSpawnerCommands,
    assets: &UiAssets,
    text: &str,
    action: SessionAction,
    point: Vec2,
    style: BlockStyle,
) {
    let BlockStyle {
        size,
        selected,
        arrow,
    } = style;
    let width = block_width(text, size);
    parent
        .spawn((
            UiButton {
                action,
                size: Vec2::new(width + size, size * 1.1),
            },
            LayoutAnchor::Fixed(point),
            Transform::from_xyz(0., 0., 52.),
            Visibility::default(),
        ))
        .with_children(|p| {
            p.spawn((
                Mesh2d(assets.square.clone()),
                MeshMaterial2d(if selected {
                    assets.selection_accent.clone()
                } else if matches!(action, SessionAction::SelectMode(_)) {
                    assets.muted.clone()
                } else {
                    assets.menu_accent.clone()
                }),
                Transform::from_scale(Vec3::new(width, size * 1.05, 1.)),
            ));
            p.spawn((
                Text2d::new(text),
                TextFont::from_font_size(size).with_font(assets.bold.clone()),
                TextColor(ThemeRole::White.day()),
                ThemeRole::White,
                Transform::from_xyz(0., size * 0.025, 0.2),
            ));
            if arrow.is_finite() {
                p.spawn((
                    Transform::from_xyz(-width * 0.5 - size * 0.55, 0., 0.3)
                        .with_rotation(Quat::from_rotation_z(arrow))
                        .with_scale(Vec3::new(size / 44., size / 44., 1.)),
                    Visibility::default(),
                ))
                .with_children(|p| {
                    for (point, size, angle) in [
                        (Vec2::new(0., 0.), Vec2::new(34., 9.), 0.),
                        (
                            Vec2::new(9., 8.),
                            Vec2::new(22., 9.),
                            -std::f32::consts::FRAC_PI_4,
                        ),
                        (
                            Vec2::new(9., -8.),
                            Vec2::new(22., 9.),
                            std::f32::consts::FRAC_PI_4,
                        ),
                    ] {
                        p.spawn((
                            Mesh2d(assets.square.clone()),
                            MeshMaterial2d(assets.ink.clone()),
                            Transform::from_xyz(point.x, point.y, 0.)
                                .with_rotation(Quat::from_rotation_z(angle))
                                .with_scale(size.extend(1.)),
                        ));
                    }
                });
            }
        });
}

pub(super) fn vignette(parent: &mut ChildSpawnerCommands, assets: &UiAssets) {
    parent.spawn((
        ScreenFill,
        Mesh2d(assets.vignette.clone()),
        MeshMaterial2d(assets.white.clone()),
        Transform::from_xyz(0., 0., 40.8).with_scale(Vec3::new(2200., 1200., 1.)),
    ));
}

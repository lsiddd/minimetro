//! Guide screen drawing.
use super::*;

pub(super) fn draw(
    p: &mut ChildSpawnerCommands,
    assets: &UiAssets,
    guide: &crate::application::guide::Guide,
) {
    p.spawn((
        Mesh2d(assets.square.clone()),
        MeshMaterial2d(assets.menu_background.clone()),
        Transform::from_xyz(0., 0., 40.).with_scale(Vec3::new(10000., 10000., 1.)),
    ));
    vignette(p, assets);
    let (title, body) = crate::application::guide::PAGES[guide.page];
    let title = bold_label(
        p,
        assets,
        title,
        21.,
        INK,
        LayoutAnchor::Fixed(Vec2::new(-385., 80.)),
    );
    p.commands()
        .entity(title)
        .insert(bevy::sprite::Anchor::CENTER_LEFT);
    let body = label(
        p,
        body,
        17.5,
        INK,
        LayoutAnchor::Fixed(Vec2::new(-385., 10.)),
    );
    p.commands().entity(body).insert((
        bevy::sprite::Anchor::TOP_LEFT,
        TextLayout::new(Justify::Left, LineBreak::WordBoundary),
        bevy::text::TextBounds::from(Vec2::new(335., 250.)),
    ));
    // Diagrams share the same destination symbols as the map, while desktop
    // gestures and keyboard shortcuts stay explicit in the accompanying text.
    for (point, shape) in [
        (Vec2::new(115., 60.), 2),
        (Vec2::new(330., -65.), 1),
        (Vec2::new(185., -141.), 0),
    ] {
        p.spawn((
            LayoutAnchor::Fixed(point),
            Transform::from_xyz(0., 0., 50.),
            Visibility::default(),
        ))
        .with_children(|p| {
            let mesh = if shape == 0 {
                &assets.circle
            } else if shape == 1 {
                &assets.square
            } else {
                &assets.triangle
            };
            let size = if shape == 1 {
                Vec2::splat(36.)
            } else if shape == 2 {
                Vec2::splat(23.)
            } else {
                Vec2::splat(19.)
            };
            for (factor, material, z) in [(1., &assets.ink, 0.), (0.68, &assets.background, 0.1)] {
                p.spawn((
                    Mesh2d(mesh.clone()),
                    MeshMaterial2d(material.clone()),
                    Transform::from_xyz(0., 0., z).with_scale((size * factor).extend(1.)),
                ));
            }
            if shape == 0 {
                p.spawn((
                    Mesh2d(assets.triangle.clone()),
                    MeshMaterial2d(assets.ink.clone()),
                    Transform::from_xyz(31., 10., 0.).with_scale(Vec3::new(8., 8., 1.)),
                ));
            }
        });
    }
    for index in 0..crate::application::guide::PAGES.len() {
        p.spawn((
            LayoutAnchor::Fixed(Vec2::new(-310. + index as f32 * 35., -180.)),
            Transform::from_xyz(0., 0., 51.),
            Visibility::default(),
        ))
        .with_children(|p| {
            p.spawn((
                Mesh2d(assets.circle.clone()),
                MeshMaterial2d(if index == guide.page {
                    assets.ink.clone()
                } else {
                    assets.muted.clone()
                }),
                Transform::from_scale(Vec3::new(7., 7., 1.)),
            ));
        });
    }
    if guide.page > 0 {
        button(
            p,
            assets,
            "←",
            SessionAction::GuidePage(false),
            LayoutAnchor::Fixed(Vec2::new(-380., -180.)),
            Vec2::splat(44.),
        );
    }
    if guide.page + 1 < crate::application::guide::PAGES.len() {
        button(
            p,
            assets,
            "→",
            SessionAction::GuidePage(true),
            LayoutAnchor::Fixed(Vec2::new(-60., -180.)),
            Vec2::splat(44.),
        );
    }
    button(
        p,
        assets,
        "VOLTAR",
        SessionAction::CloseGuide,
        LayoutAnchor::Fixed(Vec2::new(0., -215.)),
        Vec2::new(145., 40.),
    );
}

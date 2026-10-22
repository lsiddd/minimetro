//! Guide screen drawing.
use super::*;

pub(super) fn draw(
    p: &mut ChildSpawnerCommands,
    assets: &UiAssets,
    guide: &crate::application::guide::Guide,
) {
    p.spawn((
        Mesh2d(assets.square.clone()),
        MeshMaterial2d(assets.veil.clone()),
        Transform::from_xyz(0., 0., 40.).with_scale(Vec3::new(10000., 10000., 1.)),
    ));
    let (title, body) = crate::application::guide::PAGES[guide.page];
    label(
        p,
        format!(
            "GUIA  {} / {}",
            guide.page + 1,
            crate::application::guide::PAGES.len()
        ),
        16.,
        MUTED,
        LayoutAnchor::Fixed(Vec2::new(0., 190.)),
    );
    label(p, title, 34., INK, LayoutAnchor::Fixed(Vec2::new(0., 125.)));
    label(p, body, 20., INK, LayoutAnchor::Fixed(Vec2::new(0., 15.)));
    if guide.page > 0 {
        button(
            p,
            assets,
            "ANTERIOR",
            SessionAction::GuidePage(false),
            LayoutAnchor::Fixed(Vec2::new(-180., -140.)),
            Vec2::new(145., 40.),
        );
    }
    if guide.page + 1 < crate::application::guide::PAGES.len() {
        button(
            p,
            assets,
            "PRÓXIMA",
            SessionAction::GuidePage(true),
            LayoutAnchor::Fixed(Vec2::new(180., -140.)),
            Vec2::new(145., 40.),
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

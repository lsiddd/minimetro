//! Upgrade screen drawing.
use super::*;

pub(super) fn draw(
    p: &mut ChildSpawnerCommands,
    assets: &UiAssets,
    weekly: &crate::game::progression::WeeklyProgress,
    modes: &crate::game::modes::ModeSelection,
) {
    p.spawn((
        Mesh2d(assets.square.clone()),
        MeshMaterial2d(assets.veil.clone()),
        Transform::from_xyz(0.0, 0.0, 40.0).with_scale(Vec3::new(10000.0, 10000.0, 1.0)),
    ));
    label(
        p,
        if modes.active == crate::game::modes::GameMode::Endless {
            "MELHORIA DE EFICIÊNCIA".into()
        } else {
            format!("SEMANA {}", weekly.week)
        },
        15.0,
        MUTED,
        LayoutAnchor::Fixed(Vec2::new(0.0, 200.0)),
    );
    label(
        p,
        "A cidade está crescendo",
        40.0,
        INK,
        LayoutAnchor::Fixed(Vec2::new(0.0, 130.0)),
    );
    label(
        p,
        if weekly.pending_upgrades.is_some() {
            "Escolha a frota; depois, uma melhoria."
        } else {
            "Frota recebida. Escolha uma melhoria."
        },
        17.0,
        MUTED,
        LayoutAnchor::Fixed(Vec2::new(0.0, 65.0)),
    );
    if let Some(offers) = weekly.offers {
        for (i, upgrade) in offers.into_iter().enumerate() {
            let x = if i == 0 { -190.0 } else { 190.0 };
            button(
                p,
                assets,
                upgrade.title(),
                SessionAction::ChooseUpgrade(i),
                LayoutAnchor::Fixed(Vec2::new(x, -30.0)),
                Vec2::new(290.0, 50.0),
            );
            label(
                p,
                upgrade.description(),
                13.0,
                MUTED,
                LayoutAnchor::Fixed(Vec2::new(x, -95.0)),
            );
        }
    }
    label(
        p,
        "1 ou 2 para escolher",
        13.0,
        MUTED,
        LayoutAnchor::Fixed(Vec2::new(0.0, -195.0)),
    );
}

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
        "Escolha uma melhoria",
        32.0,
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
            p.spawn((
                UiButton {
                    action: SessionAction::ChooseUpgrade(i),
                    size: Vec2::new(130., 130.),
                },
                LayoutAnchor::Fixed(Vec2::new(x, -10.)),
                Transform::from_xyz(0., 0., 52.),
                Visibility::default(),
            ))
            .with_children(|p| {
                p.spawn((
                    ButtonFill,
                    Mesh2d(assets.circle.clone()),
                    MeshMaterial2d(assets.background.clone()),
                    Transform::from_scale(Vec3::new(52., 52., 1.)),
                ));
                p.spawn((
                    Transform::from_scale(Vec3::new(2.4, 2.4, 1.)),
                    Visibility::default(),
                ))
                .with_children(|p| stock_icons::upgrade(p, assets, upgrade));
            });
            label(
                p,
                upgrade.title(),
                22.,
                INK,
                LayoutAnchor::Fixed(Vec2::new(x, -80.)),
            );
            label(
                p,
                upgrade.description(),
                13.0,
                MUTED,
                LayoutAnchor::Fixed(Vec2::new(x, -120.0)),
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

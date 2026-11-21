//! Weekly locomotive receipt precedes the equipment choice.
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
        Transform::from_xyz(0., 0., 40.).with_scale(Vec3::new(10000., 10000., 1.)),
    ));
    vignette(p, assets);
    bold_label(
        p,
        assets,
        if modes.active == crate::game::modes::GameMode::Endless {
            "Eficiência".into()
        } else {
            format!("Semana {}", weekly.week + 1)
        },
        100.,
        INK,
        LayoutAnchor::Fixed(Vec2::new(-110., 302.)),
    );
    if weekly.locomotive_pending {
        label(
            p,
            "Você tem uma nova locomotiva\ndisponível.",
            40.,
            INK,
            LayoutAnchor::Fixed(Vec2::new(-80., 180.)),
        );
        p.spawn((
            UiButton {
                action: SessionAction::AcknowledgeLocomotive,
                size: Vec2::splat(260.),
            },
            LayoutAnchor::Fixed(Vec2::new(0., -59.)),
            Transform::from_xyz(0., 0., 52.),
            Visibility::default(),
        ))
        .with_children(|p| {
            p.spawn((
                Transform::from_scale(Vec3::splat(6.3)),
                Visibility::default(),
            ))
            .with_children(|p| {
                stock_icons::upgrade(p, assets, crate::game::progression::Upgrade::Locomotives)
            });
        });
        bold_label(
            p,
            assets,
            "Locomotiva",
            68.,
            INK,
            LayoutAnchor::Fixed(Vec2::new(0., -242.)),
        );
        label(
            p,
            "Clique ou pressione Enter",
            14.,
            MUTED,
            LayoutAnchor::Fixed(Vec2::new(0., -295.)),
        );
        return;
    }
    label(
        p,
        "Qual novo equipamento você prefere para\no seu metrô?",
        40.,
        INK,
        LayoutAnchor::Fixed(Vec2::new(-65., 180.)),
    );
    if let Some(offers) = weekly.offers {
        for (index, upgrade) in offers.into_iter().enumerate() {
            let x = if index == 0 { -245. } else { 245. };
            p.spawn((
                UiButton {
                    action: SessionAction::ChooseUpgrade(index),
                    size: Vec2::splat(250.),
                },
                LayoutAnchor::Fixed(Vec2::new(x, -59.)),
                Transform::from_xyz(0., 0., 52.),
                Visibility::default(),
            ))
            .with_children(|p| {
                p.spawn((
                    Transform::from_scale(Vec3::splat(6.3)),
                    Visibility::default(),
                ))
                .with_children(|p| stock_icons::upgrade(p, assets, upgrade));
            });
            bold_label(
                p,
                assets,
                match upgrade {
                    crate::game::progression::Upgrade::Carriage => "Carro",
                    crate::game::progression::Upgrade::Tunnels => "Túneis",
                    _ => upgrade.title(),
                },
                68.,
                INK,
                LayoutAnchor::Fixed(Vec2::new(x, -242.)),
            );
            if upgrade == crate::game::progression::Upgrade::Tunnels {
                bold_label(
                    p,
                    assets,
                    "2",
                    86.,
                    INK,
                    LayoutAnchor::Fixed(Vec2::new(x + 155., -12.)),
                );
            }
        }
    }
    label(
        p,
        "1 ou 2 para escolher",
        14.,
        MUTED,
        LayoutAnchor::Fixed(Vec2::new(0., -300.)),
    );
}

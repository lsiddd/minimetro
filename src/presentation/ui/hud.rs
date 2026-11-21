//! Compact play controls, with resources beside their vector symbols.
use super::*;
use crate::game::modes::GameMode;

fn rect(p: &mut ChildSpawnerCommands, assets: &UiAssets, point: Vec2, size: Vec2, angle: f32) {
    p.spawn((
        Mesh2d(assets.square.clone()),
        MeshMaterial2d(assets.ink.clone()),
        Transform::from_translation(point.extend(0.3))
            .with_rotation(Quat::from_rotation_z(angle))
            .with_scale(size.extend(1.)),
    ));
}
pub(super) fn draw(
    p: &mut ChildSpawnerCommands,
    assets: &UiAssets,
    paused: bool,
    mode: GameMode,
    layout: crate::presentation::layout::HudLayout,
) {
    let score = label(
        p,
        "0",
        24.,
        INK,
        LayoutAnchor::TopRight(Vec2::new(-200., -30.)),
    );
    p.commands()
        .entity(score)
        .insert((DynamicText::Score, bevy::sprite::Anchor::CENTER_RIGHT));
    if mode == GameMode::Endless {
        label(
            p,
            "EFICIÊNCIA / DIA",
            9.,
            MUTED,
            LayoutAnchor::TopRight(Vec2::new(-227., -52.)),
        );
    }
    p.spawn((
        LayoutAnchor::TopRight(Vec2::new(-183., -30.)),
        Transform::from_xyz(0., 0., 51.),
        Visibility::default(),
    ))
    .with_children(|p| {
        p.spawn((
            Mesh2d(assets.circle.clone()),
            MeshMaterial2d(assets.ink.clone()),
            Transform::from_xyz(2., 8., 0.3).with_scale(Vec3::new(2.5, 2.5, 1.)),
        ));
        rect(p, assets, Vec2::new(0., 1.), Vec2::new(3., 10.), -0.25);
        rect(p, assets, Vec2::new(-3., -6.), Vec2::new(2., 9.), -0.5);
        rect(p, assets, Vec2::new(3., -6.), Vec2::new(2., 9.), 0.5);
        rect(p, assets, Vec2::new(4., 3.), Vec2::new(2., 7.), 0.9);
    });
    let speed = label(
        p,
        "1×",
        14.,
        INK,
        LayoutAnchor::TopRight(Vec2::new(-128., -30.)),
    );
    p.commands().entity(speed).insert((
        DynamicText::Speed,
        UiButton {
            action: SessionAction::ToggleSpeed,
            size: Vec2::new(36., 36.),
        },
        UiHover {
            text: "Velocidade · Tab alterna entre 1× e 2×",
            size: Vec2::new(36., 36.),
        },
    ));
    let weekday = label(
        p,
        "SEG",
        14.,
        INK,
        LayoutAnchor::TopRight(Vec2::new(-78., -30.)),
    );
    p.commands().entity(weekday).insert(DynamicText::Clock);
    p.spawn((
        UiButton {
            action: if paused {
                SessionAction::Resume
            } else {
                SessionAction::Pause
            },
            size: Vec2::splat(38.),
        },
        UiHover {
            text: "Relógio · Clique ou use Espaço para pausar e continuar",
            size: Vec2::splat(38.),
        },
        ClockVisual,
        LayoutAnchor::TopRight(Vec2::new(-30., -30.)),
        Transform::from_xyz(0., 0., 52.),
        Visibility::default(),
    ))
    .with_children(|p| {
        p.spawn((
            Mesh2d(assets.circle.clone()),
            MeshMaterial2d(assets.ink.clone()),
            Transform::from_scale(Vec3::new(14., 14., 1.)),
        ));
        p.spawn((
            ClockFace,
            Mesh2d(assets.circle.clone()),
            MeshMaterial2d(assets.background.clone()),
            Transform::from_xyz(0., 0., 0.1).with_scale(Vec3::new(12.5, 12.5, 1.)),
        ));
        for index in 0..12 {
            let angle = index as f32 * std::f32::consts::TAU / 12.;
            rect(
                p,
                assets,
                Vec2::from_angle(angle) * 10.5,
                Vec2::new(if index % 3 == 0 { 3.5 } else { 2. }, 1.),
                angle,
            );
        }
        p.spawn((
            ClockHand,
            Transform::from_xyz(0., 0., 0.4),
            Visibility::default(),
        ))
        .with_children(|p| rect(p, assets, Vec2::new(0., 4.), Vec2::new(1.5, 8.), 0.));
    });
    p.spawn((
        UiButton {
            action: SessionAction::Menu,
            size: Vec2::splat(40.),
        },
        UiHover {
            text: "Menu · A partida fica suspensa",
            size: Vec2::splat(40.),
        },
        LayoutAnchor::TopLeft(Vec2::new(30., -30.)),
        Transform::from_xyz(0., 0., 52.),
        Visibility::default(),
    ))
    .with_children(|p| {
        rect(p, assets, Vec2::new(1., 0.), Vec2::new(22., 5.), 0.);
        rect(
            p,
            assets,
            Vec2::new(-6., 4.),
            Vec2::new(14., 5.),
            std::f32::consts::FRAC_PI_4,
        );
        rect(
            p,
            assets,
            Vec2::new(-6., -4.),
            Vec2::new(14., 5.),
            -std::f32::consts::FRAC_PI_4,
        );
    });
    for (index, (_x, action, counter)) in [
        (
            -260.,
            SessionAction::DeployTrain,
            Some(DynamicText::Locomotives),
        ),
        (
            -205.,
            SessionAction::AttachCarriage,
            Some(DynamicText::Carriages),
        ),
        (320., SessionAction::RecallTrain, None),
        (
            -150.,
            SessionAction::PlaceInterchange,
            Some(DynamicText::Interchanges),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let index = match index {
            0 => 0,
            1 => 1,
            2 => 4,
            _ => 2,
        };
        let point = layout.resource(index);
        if action == SessionAction::RecallTrain && mode == GameMode::Extreme {
            continue;
        }
        button(
            p,
            assets,
            "",
            action,
            LayoutAnchor::Fixed(point),
            Vec2::new(48., 36.),
        );
        if let Some(counter) = counter {
            let entity = label(
                p,
                "",
                16.,
                INK,
                LayoutAnchor::Fixed(point + Vec2::new(24., 16.)),
            );
            p.commands().entity(entity).insert(counter);
        }
    }
    p.spawn((
        UiHover {
            text: "Túneis livres · Travessias são usadas ao cruzar a água",
            size: Vec2::new(48., 64.),
        },
        LayoutAnchor::Fixed(layout.resource(3)),
        Transform::from_xyz(0., 0., 52.),
        Visibility::default(),
    ))
    .with_children(|p| {
        for y in [-4., 4.] {
            rect(p, assets, Vec2::new(0., y), Vec2::new(28., 2.), 0.);
        }
        for x in [-9., 9.] {
            rect(p, assets, Vec2::new(x, 0.), Vec2::new(2., 18.), 0.);
        }
    });
    let tunnels = label(
        p,
        "",
        16.,
        INK,
        LayoutAnchor::Fixed(layout.resource(3) + Vec2::new(24., 16.)),
    );
    p.commands().entity(tunnels).insert(DynamicText::Tunnels);
    let slots = label(p, "", 12., MUTED, LayoutAnchor::Fixed(Vec2::new(0., -275.)));
    p.commands().entity(slots).insert(DynamicText::LineSlots);
    if paused {
        label(
            p,
            "PAUSA",
            22.,
            INK,
            LayoutAnchor::Fixed(Vec2::new(0., 325.)),
        );
    }
}

//! Menu screen drawing.
use super::*;

pub(super) struct Data<'a> {
    pub status: &'a SessionStatus,
    pub result: &'a GameResult,
    pub maps: &'a crate::game::maps::MapSelection,
    pub modes: &'a crate::game::modes::ModeSelection,
    pub records: &'a crate::game::records::Records,
    pub slide: f32,
}

pub(super) fn draw(p: &mut ChildSpawnerCommands, assets: &UiAssets, data: Data) {
    let Data {
        status,
        result,
        maps,
        modes,
        records,
        slide,
    } = data;
    p.spawn((
        Mesh2d(assets.square.clone()),
        MeshMaterial2d(assets.background.clone()),
        Transform::from_xyz(0.0, 0.0, 40.0).with_scale(Vec3::new(10000.0, 10000.0, 1.0)),
    ));
    city_preview::draw(p, assets, maps.selected, slide);
    let preview = &assets.previews[crate::game::maps::CityMap::ALL
        .iter()
        .position(|city| *city == maps.selected)
        .unwrap()];
    p.spawn((
        LayoutAnchor::Fixed(Vec2::new(0., 225.)),
        Transform::from_xyz(0., 225., 0.),
        Visibility::default(),
    ))
    .with_children(|p| {
        for i in 0..3 {
            let x = (i as f32 - 1.0) * 66.0;
            p.spawn((
                Mesh2d(assets.square.clone()),
                MeshMaterial2d(preview.colors[i].clone()),
                Transform::from_xyz(x, 0.0, 50.0).with_scale(Vec3::new(54.0, 5.0, 1.0)),
            ));
            for dx in [-25.0, 25.0] {
                p.spawn((
                    Mesh2d(assets.circle.clone()),
                    MeshMaterial2d(preview.colors[i].clone()),
                    Transform::from_xyz(x + dx, 0.0, 50.1).with_scale(Vec3::new(6.0, 6.0, 1.0)),
                ));
            }
        }
    });
    label(
        p,
        "mini metro",
        78.0,
        INK,
        LayoutAnchor::Fixed(Vec2::new(0.0, 125.0)),
    );
    label(
        p,
        "Desenhe linhas. Conecte a cidade.",
        18.0,
        MUTED,
        LayoutAnchor::Fixed(Vec2::new(0.0, 65.0)),
    );
    button(
        p,
        assets,
        modes.selected.name(),
        SessionAction::NextMode,
        LayoutAnchor::Fixed(Vec2::new(0.0, 30.0)),
        Vec2::new(210.0, 28.0),
    );
    button(
        p,
        assets,
        maps.selected.name(),
        SessionAction::NextMap,
        LayoutAnchor::Fixed(Vec2::new(0.0, -10.0)),
        Vec2::new(260.0, 32.0),
    );
    if let Some(best) = records.best(maps.selected, modes.selected) {
        label(
            p,
            format!("RECORDE PESSOAL  {best}"),
            13.,
            MUTED,
            LayoutAnchor::Fixed(Vec2::new(0., -270.)),
        );
    }
    let resume = status.started && result.station.is_none();
    button(
        p,
        assets,
        if resume { "CONTINUAR" } else { "JOGAR" },
        if resume {
            SessionAction::Resume
        } else {
            SessionAction::NewGame
        },
        LayoutAnchor::Fixed(Vec2::new(0.0, -65.0)),
        Vec2::new(210.0, 46.0),
    );
    if resume {
        button(
            p,
            assets,
            "NOVO JOGO",
            SessionAction::NewGame,
            LayoutAnchor::Fixed(Vec2::new(0.0, -125.0)),
            Vec2::new(210.0, 40.0),
        );
    }
    label(
        p,
        if modes.selected == crate::game::modes::GameMode::Creative {
            format!(
                "Estações: {} passageiros · Recursos ilimitados",
                maps.selected.rules().station_capacity
            )
        } else {
            maps.selected.rules().description()
        },
        12.0,
        MUTED,
        LayoutAnchor::Fixed(Vec2::new(0., -170.)),
    );
    label(
        p,
        "Leve cada passageiro até uma estação do mesmo formato.",
        14.0,
        MUTED,
        LayoutAnchor::Fixed(Vec2::new(0.0, -200.0)),
    );
    label(
        p,
        "Arraste entre estações para criar sua primeira linha.",
        14.0,
        MUTED,
        LayoutAnchor::Fixed(Vec2::new(0.0, -225.0)),
    );
}

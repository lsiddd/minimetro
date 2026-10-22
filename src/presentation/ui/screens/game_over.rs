//! Game over screen drawing.
use super::*;

pub(super) struct Data<'a> {
    pub result: &'a GameResult,
    pub maps: &'a crate::game::maps::MapSelection,
    pub modes: &'a crate::game::modes::ModeSelection,
    pub records: &'a crate::game::records::Records,
    pub history: &'a crate::game::statistics::SessionHistory,
    pub statistics_view: &'a crate::application::statistics::StatisticsView,
}

pub(super) fn draw(p: &mut ChildSpawnerCommands, assets: &UiAssets, data: Data) {
    let Data {
        result,
        maps,
        modes,
        records,
        history,
        statistics_view,
    } = data;
    statistics_ui::summary(p, assets, history, statistics_view.metric);
    p.spawn((
        Mesh2d(assets.square.clone()),
        MeshMaterial2d(assets.veil.clone()),
        Transform::from_xyz(0.0, 0.0, 40.0).with_scale(Vec3::new(10000.0, 10000.0, 1.0)),
    ));
    label(
        p,
        "A cidade parou",
        36.0,
        INK,
        LayoutAnchor::Fixed(Vec2::new(-190.0, 150.0)),
    );
    label(
        p,
        result.delivered.to_string(),
        86.0,
        INK,
        LayoutAnchor::Fixed(Vec2::new(-190.0, 65.0)),
    );
    label(
        p,
        "passageiros transportados",
        17.0,
        MUTED,
        LayoutAnchor::Fixed(Vec2::new(-190.0, 5.0)),
    );
    label(
        p,
        format!(
            "{} {} · uma estação ficou superlotada",
            result.days,
            if result.days == 1 { "dia" } else { "dias" }
        ),
        14.0,
        MUTED,
        LayoutAnchor::Fixed(Vec2::new(-190.0, -30.0)),
    );
    if let Some(best) = records.best(maps.active, modes.active) {
        label(
            p,
            format!("RECORDE PESSOAL  {best}"),
            13.,
            MUTED,
            LayoutAnchor::Fixed(Vec2::new(-190., -65.)),
        );
    }
    button(
        p,
        assets,
        "TENTAR NOVAMENTE",
        SessionAction::NewGame,
        LayoutAnchor::Fixed(Vec2::new(-190.0, -110.0)),
        Vec2::new(230.0, 46.0),
    );
    button(
        p,
        assets,
        "CONTINUAR NO INFINITO",
        SessionAction::ContinueEndless,
        LayoutAnchor::Fixed(Vec2::new(-190.0, -170.0)),
        Vec2::new(260.0, 40.0),
    );
    button(
        p,
        assets,
        "MENU PRINCIPAL",
        SessionAction::Menu,
        LayoutAnchor::Fixed(Vec2::new(-190.0, -225.0)),
        Vec2::new(230.0, 40.0),
    );
}

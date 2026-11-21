//! Statistics screen drawing.
use super::*;

pub(super) fn draw(
    p: &mut ChildSpawnerCommands,
    assets: &UiAssets,
    history: &crate::game::statistics::SessionHistory,
    statistics_view: &crate::application::statistics::StatisticsView,
    language: crate::application::settings::Language,
) {
    p.spawn((
        Mesh2d(assets.square.clone()),
        MeshMaterial2d(assets.veil.clone()),
        Transform::from_xyz(0., 0., 40.).with_scale(Vec3::new(10000., 10000., 1.)),
    ));
    statistic_plot::draw(p, assets, history, statistics_view, language);
}

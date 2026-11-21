//! Defeat actions preserve the failed station as the blurred map focus.
use super::*;
pub(super) struct Data<'a> {
    pub result: &'a GameResult,
    pub maps: &'a crate::game::maps::MapSelection,
    pub modes: &'a crate::game::modes::ModeSelection,
    pub records: &'a crate::game::records::Records,
    pub preferences: &'a crate::application::settings::UserPreferences,
}
pub(super) fn draw(p: &mut ChildSpawnerCommands, assets: &UiAssets, data: Data) {
    let Data {
        result,
        maps,
        modes,
        records,
        preferences,
    } = data;
    let tr = |pt, en| preferences.language.text(pt, en);
    p.spawn((
        Mesh2d(assets.square.clone()),
        MeshMaterial2d(assets.veil.clone()),
        Transform::from_xyz(0., 0., 40.).with_scale(Vec3::new(10000., 10000., 1.)),
    ));
    vignette(p, assets);
    bold_label(
        p,
        assets,
        format!(
            "{} {}",
            result.delivered,
            tr("passageiros transportados", "passengers transported")
        ),
        32.,
        INK,
        LayoutAnchor::Fixed(Vec2::new(0., 245.)),
    );
    if let Some(best) = records.best(maps.active, modes.active) {
        label(
            p,
            format!("{} {best}", tr("Melhor:", "Best:")),
            18.,
            MUTED,
            LayoutAnchor::Fixed(Vec2::new(0., 200.)),
        );
    }
    for (text, action, y, size) in [
        (
            tr("Reiniciar", "Restart"),
            SessionAction::RestartCurrent,
            100.,
            58.,
        ),
        (
            tr("Continuar no Infinito", "Continue in Endless"),
            SessionAction::ContinueEndless,
            -5.,
            43.,
        ),
        (
            tr("Continuar no Criativo", "Continue in Creative"),
            SessionAction::ContinueCreative,
            -110.,
            43.,
        ),
        (tr("Menu", "Menu"), SessionAction::Menu, -215., 58.),
    ] {
        block_button(
            p,
            assets,
            text,
            action,
            Vec2::new(0., y),
            BlockStyle {
                size,
                selected: false,
                arrow: if action == SessionAction::Menu {
                    std::f32::consts::PI
                } else {
                    0.
                },
            },
        );
    }
}

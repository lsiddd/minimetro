//! Gameplay screen drawing.
use super::*;

pub(super) struct Data<'a> {
    pub state: &'a State<GameState>,
    pub modes: &'a crate::game::modes::ModeSelection,
    pub editor: &'a crate::game::creative::CreativeEditor,
    pub demand: &'a crate::game::passengers::PassengerDemand,
    pub preferences: &'a crate::application::settings::UserPreferences,
    pub layout: crate::presentation::layout::HudLayout,
}
pub(super) fn draw(p: &mut ChildSpawnerCommands, assets: &UiAssets, data: Data) {
    let Data {
        state,
        modes,
        editor,
        demand,
        preferences,
        layout,
    } = data;
    if modes.active == crate::game::modes::GameMode::Creative {
        button(
            p,
            assets,
            &format!("EDITOR: {}", editor.tool.name()),
            SessionAction::CreativeTool,
            LayoutAnchor::Fixed(Vec2::new(-190., 270.)),
            Vec2::new(180., 30.),
        );
        button(
            p,
            assets,
            crate::game::creative::shape_name(editor.shape),
            SessionAction::CreativeShape,
            LayoutAnchor::Fixed(Vec2::new(0., 270.)),
            Vec2::new(170., 30.),
        );
        button(
            p,
            assets,
            if demand.enabled {
                "DEMANDA: SIM"
            } else {
                "DEMANDA: NÃO"
            },
            SessionAction::CreativeDemand,
            LayoutAnchor::Fixed(Vec2::new(190., 270.)),
            Vec2::new(170., 30.),
        );
    }
    let paused = *state.get() == GameState::Paused;
    if paused {
        let tr = |pt, en| preferences.language.text(pt, en);
        let slot = (layout.half_size.x * 0.5).min(92.);
        for (index, (text, action)) in [
            (tr("Continuar", "Continue"), SessionAction::Resume),
            (tr("Reiniciar", "Restart"), SessionAction::RestartCurrent),
            (tr("Opções", "Options"), SessionAction::OpenOptions),
            (tr("Sair", "Exit"), SessionAction::Menu),
        ]
        .into_iter()
        .enumerate()
        {
            button(
                p,
                assets,
                text,
                action,
                LayoutAnchor::Bottom(Vec2::new((index as f32 - 1.5) * slot, 24.)),
                Vec2::new(slot - 4., 40.),
            );
        }
    }
    hud::draw(p, assets, paused, modes.active, layout);
    let agent = label(
        p,
        "",
        14.0,
        INK,
        LayoutAnchor::TopLeft(Vec2::new(330., -95.)),
    );
    p.commands().entity(agent).insert(AgentLabel);
    let hint = label(
        p,
        "",
        12.0,
        INK,
        LayoutAnchor::Bottom(Vec2::new(
            0.,
            if !paused {
                38.
            } else if layout.mobile {
                83.
            } else {
                126.
            },
        )),
    );
    p.commands().entity(hint).insert(DynamicText::Hint);
}

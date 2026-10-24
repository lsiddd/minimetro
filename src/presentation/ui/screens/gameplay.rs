//! Gameplay screen drawing.
use super::*;

pub(super) fn draw(
    p: &mut ChildSpawnerCommands,
    assets: &UiAssets,
    state: &State<GameState>,
    modes: &crate::game::modes::ModeSelection,
    editor: &crate::game::creative::CreativeEditor,
    demand: &crate::game::passengers::PassengerDemand,
) {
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
    hud::draw(p, assets, *state.get() == GameState::Paused, modes.active);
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
        MUTED,
        LayoutAnchor::Bottom(Vec2::new(0.0, 38.0)),
    );
    p.commands().entity(hint).insert(DynamicText::Hint);
}

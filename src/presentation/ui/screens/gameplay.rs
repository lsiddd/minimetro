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
    if *state.get() == GameState::Paused {
        p.spawn((
            Mesh2d(assets.square.clone()),
            MeshMaterial2d(assets.veil.clone()),
            Transform::from_xyz(0., 0., 40.).with_scale(Vec3::new(10000., 10000., 1.)),
        ));
        vignette(p, assets);
        for (text, action, y, angle) in [
            (
                preferences.language.text("Continuar", "Continue"),
                SessionAction::Resume,
                91.,
                0.,
            ),
            (
                preferences.language.text("Reiniciar", "Restart"),
                SessionAction::RestartCurrent,
                -1.,
                -std::f32::consts::FRAC_PI_4,
            ),
            (
                preferences.language.text("Sair", "Exit"),
                SessionAction::Menu,
                -93.,
                -std::f32::consts::FRAC_PI_2,
            ),
        ] {
            block_button(
                p,
                assets,
                text,
                action,
                Vec2::new(-184. + block_width(text, 84.) * 0.5, y),
                BlockStyle {
                    size: 84.,
                    selected: false,
                    arrow: angle,
                },
            );
        }
        button(
            p,
            assets,
            preferences.language.text("OPÇÕES", "OPTIONS"),
            SessionAction::OpenOptions,
            LayoutAnchor::Bottom(Vec2::new(0., 75.)),
            Vec2::new(150., 44.),
        );
    }
    hud::draw(
        p,
        assets,
        *state.get() == GameState::Paused,
        modes.active,
        layout,
    );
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

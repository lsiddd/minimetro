//! Dynamic labels and their reveal animation.
use super::*;
use crate::{
    application::settings::Language,
    game::{creative::EditorTool, modes::GameMode},
    presentation::{input::MapTool, vehicle_input::VehicleSource},
};

type ClockVisuals<'w, 's> = (
    Query<'w, 's, Entity, With<ClockVisual>>,
    Query<'w, 's, &'static Children>,
    Query<'w, 's, (&'static mut MeshMaterial2d<ColorMaterial>, Has<ClockFace>)>,
);
type DynamicContext<'w> = (
    Res<'w, PassengerStats>,
    Res<'w, GameClock>,
    Res<'w, State<GameState>>,
    Res<'w, Time<Virtual>>,
    Res<'w, crate::application::settings::UserPreferences>,
);
pub(super) fn update_text(
    context: DynamicContext,
    hud: HudState,
    mut labels: Query<(&DynamicText, &mut Text2d)>,
    mut hands: Query<&mut Transform, With<ClockHand>>,
    clock_visuals: ClockVisuals,
    assets: Res<UiAssets>,
) {
    let (stats, clock, state, time, preferences) = context;
    let (clocks, children, mut clock_parts) = clock_visuals;
    for (kind, mut text) in &mut labels {
        let value = match kind {
            DynamicText::PhotoNotice => hud.photo.notice.clone().unwrap_or_default(),
            DynamicText::LineSlots => {
                if hud.modes.active == GameMode::Creative
                    || (*state.get() != GameState::Paused
                        && !hud.pointer.highlight_line
                        && hud.vehicles.drag.is_none())
                {
                    String::new()
                } else {
                    format!(
                        "{} {}: {}/{} {}",
                        preferences.language.text("Linha", "Line"),
                        hud.network.selected + 1,
                        hud.fleet.line_load.0[hud.network.selected],
                        hud.maps.active.rules().trains_per_line(),
                        preferences.language.text("locomotivas", "locomotives"),
                    )
                }
            }
            DynamicText::Locomotives
            | DynamicText::Carriages
            | DynamicText::Tunnels
            | DynamicText::Interchanges
                if hud.modes.active == GameMode::Creative =>
            {
                "∞".into()
            }
            DynamicText::Locomotives => hud.fleet.locomotives_free.to_string(),
            DynamicText::Carriages => hud.fleet.carriages_free.to_string(),
            DynamicText::Tunnels => hud.tunnels.available.to_string(),
            DynamicText::Interchanges => hud.interchanges.free.to_string(),
            DynamicText::Score => {
                if hud.modes.active == GameMode::Endless {
                    format!("{:.1}", hud.efficiency.per_day())
                } else {
                    stats.delivered.to_string()
                }
            }
            DynamicText::Clock => clock.weekday().into(),
            DynamicText::Speed => {
                if time.relative_speed() > 1.0 {
                    "2×".into()
                } else {
                    "1×".into()
                }
            }
            DynamicText::Hint => hud.hint(*state.get(), preferences.language),
        };
        let value = super::localization::translate(value, preferences.language);
        if text.0 != value {
            text.0 = value;
        }
    }
    let dark = ((clock.elapsed / (crate::game::state::DAY_SECONDS * 0.5)).floor() as u64) % 2 == 1;
    for entity in &clocks {
        for child in children.iter_descendants(entity) {
            if let Ok((mut material, face)) = clock_parts.get_mut(child) {
                material.0 = if face != dark {
                    assets.background.clone()
                } else {
                    assets.ink.clone()
                };
            }
        }
    }
    for mut transform in &mut hands {
        transform.rotation = Quat::from_rotation_z(
            (-clock.elapsed / (crate::game::state::DAY_SECONDS * 0.5) * std::f64::consts::TAU)
                as f32,
        );
    }
}
pub(super) fn fade_text(
    time: Res<Time<Real>>,
    state: Res<State<GameState>>,
    mut texts: Query<(Ref<FadeText>, &mut TextColor)>,
    preferences: Option<Res<crate::application::settings::UserPreferences>>,
    flow: Option<Res<crate::application::session::MenuFlow>>,
) {
    for (fade, mut color) in &mut texts {
        // Rebuilding controls within the same screen must not flash the whole UI.
        if preferences.as_ref().is_some_and(|p| p.reduced_motion) {
            color.0.set_alpha(1.);
            continue;
        }
        if fade.is_added()
            && !state.is_changed()
            && !flow.as_ref().is_some_and(|flow| flow.is_changed())
        {
            color.0.set_alpha(1.);
            continue;
        }
        let alpha = color.0.alpha();
        if alpha < 1. {
            color
                .0
                .set_alpha((alpha + time.delta_secs() / 0.25).min(1.));
        }
    }
}

#[derive(bevy::ecs::system::SystemParam)]
pub(super) struct HudState<'w> {
    pointer: Res<'w, PointerState>,
    tunnels: Res<'w, crate::game::terrain::TunnelUsage>,
    fleet: Res<'w, crate::game::fleet::FleetUsage>,
    interchanges: Res<'w, crate::game::interchanges::InterchangeUsage>,
    vehicles: Res<'w, crate::presentation::vehicle_input::VehicleDragState>,
    modes: Res<'w, crate::game::modes::ModeSelection>,
    efficiency: Res<'w, crate::game::modes::Efficiency>,
    editor: Res<'w, crate::game::creative::CreativeEditor>,
    network: Res<'w, crate::game::network::Network>,
    hover_hint: Res<'w, HoverHint>,
    photo: Res<'w, crate::presentation::photo::Photo>,
    maps: Res<'w, crate::game::maps::MapSelection>,
}

impl HudState<'_> {
    fn hint(&self, state: GameState, language: Language) -> String {
        if let Some(notice) = &self.photo.notice {
            notice.clone()
        } else if let Some(hint) = self.hover_hint.0 {
            hint.into()
        } else if self.modes.active == GameMode::Creative && !self.editor.displaced.is_empty() {
            format!(
                "{} {}",
                self.editor.displaced.len(),
                language.text("passageiros aguardam uma estação · Use EDITOR: ADICIONAR para restaurar a fila", "passengers are waiting for a station · Use EDITOR: ADD to restore the queue")
            )
        } else if self.modes.active == GameMode::Creative && self.editor.tool != EditorTool::Routes
        {
            if self.editor.notice.is_empty() {
                format!(
                    "{} · {}: {}",
                    language.text("Criativo", "Creative"),
                    super::localization::translate(self.editor.tool.name().to_owned(), language),
                    language.text(
                        "clique no mapa ou numa estação · Esc volta às rotas",
                        "click the map or a station · Esc returns to routes"
                    )
                )
            } else {
                self.editor.notice.clone()
            }
        } else if let Some(drag) = self.vehicles.drag {
            if drag.target.is_some() {
                if matches!(
                    drag.source,
                    VehicleSource::StockLocomotive | VehicleSource::Locomotive(_)
                ) {
                    "Solte para alocar ou redistribuir · Shift inverte o sentido · Esc cancela"
                        .into()
                } else {
                    "Solte para acoplar ou redistribuir o vagão · Esc cancela".into()
                }
            } else {
                "Arraste até uma linha, trem ou estoque · Esc cancela".into()
            }
        } else if self.fleet.pending_transfers > 0 {
            "Redistribuição agendada: aguardando desembarque na próxima estação".into()
        } else if self.pointer.tool == MapTool::Interchange {
            "Solte sobre uma estação para criar uma integração · Esc cancela".into()
        } else if let Some(error) = self.pointer.error {
            use crate::game::terrain::TunnelError;
            match error {
                TunnelError::InvalidRoute => {
                    "Rota inválida: autocruzamento ou mais de quatro linhas no trecho".into()
                }
                TunnelError::Insufficient { required, total } => match language {
                    Language::Portuguese => format!(
                        "Túneis insuficientes: {required} necessários, {total} disponíveis no total"
                    ),
                    Language::English => format!(
                        "Not enough tunnels: {required} required, {total} available in total"
                    ),
                },
            }
        } else if self
            .pointer
            .draft
            .as_ref()
            .is_some_and(|draft| draft.insertion_gap().is_some())
        {
            "Inclua estações no trecho · Volte para desfazer · Solte para confirmar · Esc cancela"
                .into()
        } else if state == GameState::Paused {
            "Edite sua rede com calma · Espaço para continuar".into()
        } else if self.pointer.draft.is_some() {
            "Solte para confirmar · Esc para cancelar".into()
        } else if self.modes.active == GameMode::Extreme {
            "Extremo · Linhas só podem crescer pelas pontas · Veículos alocados são permanentes"
                .into()
        } else if self.modes.active == GameMode::Endless {
            format!(
                "{} {:.0} {}",
                language.text("Infinito · Próxima melhoria:", "Endless · Next upgrade:"),
                self.efficiency.next_target(),
                language.text(
                    "passageiros/dia · Média dos últimos sete dias",
                    "passengers/day · Seven-day average"
                )
            )
        } else {
            String::new()
        }
    }
}

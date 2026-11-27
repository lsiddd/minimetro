//! Dynamic labels and their reveal animation.
use super::*;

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
    pointer: HudState,
    mut labels: Query<(&DynamicText, &mut Text2d)>,
    mut hands: Query<&mut Transform, With<ClockHand>>,
    clock_visuals: ClockVisuals,
    assets: Res<UiAssets>,
) {
    let (stats, clock, state, time, preferences) = context;
    let (clocks, children, mut clock_parts) = clock_visuals;
    for (kind, mut text) in &mut labels {
        let value = match kind {
            DynamicText::PhotoNotice => pointer.10.notice.clone().unwrap_or_default(),
            DynamicText::LineSlots => {
                if pointer.5.active == crate::game::modes::GameMode::Creative
                    || (*state.get() != GameState::Paused
                        && !pointer.0.highlight_line
                        && pointer.4.drag.is_none())
                {
                    String::new()
                } else {
                    format!(
                        "Linha {}: {}/{} locomotivas",
                        pointer.8.selected + 1,
                        pointer.2.line_load.0[pointer.8.selected],
                        pointer.11.active.rules().trains_per_line()
                    )
                }
            }
            DynamicText::Locomotives
            | DynamicText::Carriages
            | DynamicText::Tunnels
            | DynamicText::Interchanges
                if pointer.5.active == crate::game::modes::GameMode::Creative =>
            {
                "∞".into()
            }
            DynamicText::Locomotives => pointer.2.locomotives_free.to_string(),
            DynamicText::Carriages => pointer.2.carriages_free.to_string(),
            DynamicText::Tunnels => pointer.1.available.to_string(),
            DynamicText::Interchanges => pointer.3.free.to_string(),
            DynamicText::Score => {
                if pointer.5.active == crate::game::modes::GameMode::Endless {
                    format!("{:.1}", pointer.6.per_day())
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
            DynamicText::Hint => {
                if let Some(notice) = &pointer.10.notice {
                    notice.clone()
                } else if let Some(hint) = pointer.9.0 {
                    hint.into()
                } else if pointer.5.active == crate::game::modes::GameMode::Creative
                    && !pointer.7.displaced.is_empty()
                {
                    format!(
                        "{} passageiros aguardam uma estação · Use EDITOR: ADICIONAR para restaurar a fila",
                        pointer.7.displaced.len()
                    )
                } else if pointer.5.active == crate::game::modes::GameMode::Creative
                    && pointer.7.tool != crate::game::creative::EditorTool::Routes
                {
                    if pointer.7.notice.is_empty() {
                        format!(
                            "Criativo · {}: clique no mapa ou numa estação · Esc volta às rotas",
                            pointer.7.tool.name()
                        )
                    } else {
                        pointer.7.notice.clone()
                    }
                } else if let Some(drag) = pointer.4.drag {
                    if drag.target.is_some() {
                        if matches!(
                            drag.source,
                            crate::presentation::vehicle_input::VehicleSource::StockLocomotive
                                | crate::presentation::vehicle_input::VehicleSource::Locomotive(_)
                        ) {
                            "Solte para alocar ou redistribuir · Shift inverte o sentido · Esc cancela".into()
                        } else {
                            "Solte para acoplar ou redistribuir o vagão · Esc cancela".into()
                        }
                    } else {
                        "Arraste até uma linha, trem ou estoque · Esc cancela".into()
                    }
                } else if pointer.2.pending_transfers > 0 {
                    "Redistribuição agendada: aguardando desembarque na próxima estação".into()
                } else if pointer.0.tool == crate::presentation::input::MapTool::Interchange {
                    "Solte sobre uma estação para criar uma integração · Esc cancela".into()
                } else if let Some(error) = pointer.0.error {
                    use crate::game::terrain::TunnelError;
                    match error {
                        TunnelError::InvalidRoute => {
                            "Rota inválida: autocruzamento ou mais de quatro linhas no trecho".into()
                        }
                        TunnelError::Insufficient { required, total } => format!(
                            "Túneis insuficientes: {required} necessários, {total} disponíveis no total"
                        ),
                    }
                } else if pointer
                    .0
                    .draft
                    .as_ref()
                    .is_some_and(|draft| draft.insertion_gap().is_some())
                {
                    "Inclua estações no trecho · Volte para desfazer · Solte para confirmar · Esc cancela".into()
                } else if *state.get() == GameState::Paused {
                    "Edite sua rede com calma · Espaço para continuar".into()
                } else if pointer.0.draft.is_some() {
                    "Solte para confirmar · Esc para cancelar".into()
                } else if pointer.5.active == crate::game::modes::GameMode::Extreme {
                    "Extremo · Linhas só podem crescer pelas pontas · Veículos alocados são permanentes".into()
                } else if pointer.5.active == crate::game::modes::GameMode::Endless {
                    format!(
                        "Infinito · Próxima melhoria: {:.0} passageiros/dia · Média dos últimos sete dias",
                        pointer.6.next_target()
                    )
                } else {
                    String::new()
                }
            }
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

type HudState<'w> = (
    Res<'w, PointerState>,
    Res<'w, crate::game::terrain::TunnelUsage>,
    Res<'w, crate::game::fleet::FleetUsage>,
    Res<'w, crate::game::interchanges::InterchangeUsage>,
    Res<'w, crate::presentation::vehicle_input::VehicleDragState>,
    Res<'w, crate::game::modes::ModeSelection>,
    Res<'w, crate::game::modes::Efficiency>,
    Res<'w, crate::game::creative::CreativeEditor>,
    Res<'w, crate::game::network::Network>,
    Res<'w, HoverHint>,
    Res<'w, crate::presentation::photo::Photo>,
    Res<'w, crate::game::maps::MapSelection>,
);

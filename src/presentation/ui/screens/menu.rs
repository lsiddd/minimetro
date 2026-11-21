//! Home, city, mode and options are distinct screens of the navigation flow.
use super::*;
use crate::application::{
    session::{MenuFlow, MenuScreen},
    settings::{Appearance, AudioSettings, UserPreferences},
};
pub(super) struct Data<'a> {
    pub status: &'a SessionStatus,
    pub result: &'a GameResult,
    pub maps: &'a crate::game::maps::MapSelection,
    pub modes: &'a crate::game::modes::ModeSelection,
    pub records: &'a crate::game::records::Records,
    pub flow: &'a MenuFlow,
    pub preferences: &'a UserPreferences,
    pub audio: &'a AudioSettings,
    pub appearance: &'a Appearance,
    pub daily: &'a crate::application::session::daily::DailyChallenge,
    pub recovery: &'a crate::application::session::PersistenceRecovery,
    pub achievements: &'a crate::game::records::AchievementProgress,
    pub slide: f32,
}
fn scenery(p: &mut ChildSpawnerCommands, assets: &UiAssets) {
    p.spawn((
        Mesh2d(assets.square.clone()),
        MeshMaterial2d(assets.menu_background.clone()),
        Transform::from_xyz(0., 0., 40.).with_scale(Vec3::new(10000., 10000., 1.)),
    ));
    // An original vector composition of the menu's peripheral transit lines.
    for (a, b, line) in [
        (Vec2::new(-900., -260.), Vec2::new(-250., 420.), 3),
        (Vec2::new(-900., -202.), Vec2::new(-481., -202.), 2),
        (Vec2::new(-481., -202.), Vec2::new(-210., -473.), 2),
        (Vec2::new(466., -800.), Vec2::new(466., 420.), 1),
        (Vec2::new(433., -400.), Vec2::new(433., -82.), 4),
        (Vec2::new(433., -82.), Vec2::new(900., 400.), 4),
        (Vec2::new(400., -800.), Vec2::new(400., 310.), 0),
        (Vec2::new(400., 310.), Vec2::new(290., 420.), 0),
    ] {
        let delta = b - a;
        p.spawn((
            Mesh2d(assets.square.clone()),
            MeshMaterial2d(assets.menu_lines[line].clone()),
            Transform::from_translation(((a + b) * 0.5).extend(40.2))
                .with_rotation(Quat::from_rotation_z(delta.y.atan2(delta.x)))
                .with_scale(Vec3::new(delta.length(), 35., 1.)),
        ));
        for point in [a, b] {
            p.spawn((
                Mesh2d(assets.circle.clone()),
                MeshMaterial2d(assets.menu_lines[line].clone()),
                Transform::from_xyz(point.x, point.y, 40.2).with_scale(Vec3::new(17.5, 17.5, 1.)),
            ));
        }
    }
}
fn option_arrow(
    p: &mut ChildSpawnerCommands,
    assets: &UiAssets,
    action: SessionAction,
    point: Vec2,
    right: bool,
) {
    p.spawn((
        UiButton {
            action,
            size: Vec2::splat(44.),
        },
        LayoutAnchor::Fixed(point),
        Transform::from_xyz(0., 0., 52.),
        Visibility::default(),
    ))
    .with_children(|p| {
        p.spawn((
            Mesh2d(assets.triangle.clone()),
            MeshMaterial2d(assets.ink.clone()),
            Transform::from_rotation(Quat::from_rotation_z(if right {
                -std::f32::consts::FRAC_PI_2
            } else {
                std::f32::consts::FRAC_PI_2
            }))
            .with_scale(Vec3::new(16., 16., 1.)),
        ));
    });
}
fn option_toggle(
    p: &mut ChildSpawnerCommands,
    assets: &UiAssets,
    action: SessionAction,
    point: Vec2,
    checked: bool,
) {
    p.spawn((
        UiButton {
            action,
            size: Vec2::splat(56.),
        },
        LayoutAnchor::Fixed(point),
        Transform::from_xyz(0., 0., 52.),
        Visibility::default(),
    ))
    .with_children(|p| {
        p.spawn((
            Mesh2d(assets.circle.clone()),
            MeshMaterial2d(assets.ink.clone()),
            Transform::from_scale(Vec3::new(26., 26., 1.)),
        ));
        if checked {
            p.spawn((
                Mesh2d(assets.circle.clone()),
                MeshMaterial2d(assets.menu_background.clone()),
                Transform::from_xyz(0., 0., 0.1).with_scale(Vec3::new(23., 23., 1.)),
            ));
        }
        let role = if checked { INK } else { ThemeRole::White };
        p.spawn((
            Text2d::new(if checked { "✓" } else { "×" }),
            TextFont::from_font_size(40.).with_font(assets.bold.clone()),
            TextColor(role.day()),
            role,
            Transform::from_xyz(0., 1., 0.2),
        ));
    });
}
pub(super) fn draw(p: &mut ChildSpawnerCommands, assets: &UiAssets, data: Data) {
    let Data {
        status,
        result,
        maps,
        modes,
        records,
        flow,
        preferences,
        audio,
        appearance,
        daily,
        recovery,
        achievements,
        slide,
    } = data;
    let tr = |pt, en| preferences.language.text(pt, en);
    scenery(p, assets);
    if recovery.session || recovery.preferences {
        button(
            p,
            assets,
            tr("ARQUIVAR E RECUPERAR SAVE", "ARCHIVE AND RECOVER SAVE"),
            SessionAction::RecoverPersistence,
            LayoutAnchor::Bottom(Vec2::new(0., 35.)),
            Vec2::new(310., 44.),
        );
    }
    vignette(p, assets);
    match flow.screen {
        MenuScreen::Home => {
            for (text, action, y, angle) in [
                (tr("Jogar", "Play"), SessionAction::ShowCities, 158., 0.),
                (
                    tr("Continuar", "Continue"),
                    SessionAction::Resume,
                    63.,
                    std::f32::consts::FRAC_PI_4,
                ),
                (
                    tr("Diário", "Daily"),
                    SessionAction::ShowDaily,
                    -32.,
                    -std::f32::consts::FRAC_PI_4,
                ),
                (
                    tr("Opções", "Options"),
                    SessionAction::OpenOptions,
                    -127.,
                    -std::f32::consts::FRAC_PI_2,
                ),
            ] {
                if action == SessionAction::Resume && (!status.started || result.station.is_some())
                {
                    continue;
                }
                let y = if !status.started && y < 158. {
                    y + 95.
                } else {
                    y
                };
                block_button(
                    p,
                    assets,
                    text,
                    action,
                    Vec2::new(-194. + block_width(text, 84.) * 0.5, y),
                    BlockStyle {
                        size: 84.,
                        selected: false,
                        arrow: angle,
                    },
                );
            }
        }
        MenuScreen::Cities => {
            // The existing catalogue is retained; city navigation is independent
            // from choosing a mode or starting a new simulation.
            city_preview::draw(p, assets, maps.selected, slide);
            bold_label(
                p,
                assets,
                maps.selected.name(),
                54.,
                INK,
                LayoutAnchor::Fixed(Vec2::new(-210., 180.)),
            );
            label(
                p,
                maps.selected.rule_hint(),
                19.,
                INK,
                LayoutAnchor::Fixed(Vec2::new(-210., 20.)),
            );
            if let Some(best) = records.best(maps.selected, modes.selected) {
                label(
                    p,
                    format!("{} {best}", tr("Melhor", "Best")),
                    24.,
                    INK,
                    LayoutAnchor::Fixed(Vec2::new(-210., -100.)),
                );
            }
            block_button(
                p,
                assets,
                tr("Jogar", "Play"),
                SessionAction::NewGame,
                Vec2::new(-180., -205.),
                BlockStyle {
                    size: 45.,
                    selected: true,
                    arrow: 0.,
                },
            );
            block_button(
                p,
                assets,
                tr("Modo", "Mode"),
                SessionAction::ShowModes,
                Vec2::new(-180., -270.),
                BlockStyle {
                    size: 35.,
                    selected: true,
                    arrow: -std::f32::consts::FRAC_PI_2,
                },
            );
            button(
                p,
                assets,
                "←",
                SessionAction::ShowHome,
                LayoutAnchor::TopLeft(Vec2::new(45., -45.)),
                Vec2::splat(48.),
            );
        }
        MenuScreen::Modes => {
            use crate::game::modes::GameMode;
            let selected = modes.selected;
            for (index, mode) in [
                GameMode::Normal,
                GameMode::Extreme,
                GameMode::Endless,
                GameMode::Creative,
            ]
            .into_iter()
            .enumerate()
            {
                let name = match mode {
                    GameMode::Normal => tr("Normal", "Normal"),
                    GameMode::Extreme => tr("Extremo", "Extreme"),
                    GameMode::Endless => tr("Infinito", "Endless"),
                    GameMode::Creative => tr("Criativo", "Creative"),
                };
                let unlocked = achievements.mode_unlocked(maps.selected, mode);
                let name = if unlocked {
                    name.to_owned()
                } else {
                    format!("{name} ·")
                };
                block_button(
                    p,
                    assets,
                    &name,
                    SessionAction::SelectMode(mode),
                    Vec2::new(0., 237. - index as f32 * 90.),
                    BlockStyle {
                        size: if mode == selected { 90. } else { 66. },
                        selected: mode == selected,
                        arrow: f32::NAN,
                    },
                );
            }
            let desc = match selected {
                GameMode::Normal => tr(
                    "Não permita que as estações lotem.",
                    "Keep stations from overcrowding.",
                ),
                GameMode::Extreme => tr(
                    "Planeje com cuidado: as linhas são permanentes.",
                    "Plan carefully: lines are permanent.",
                ),
                GameMode::Endless => tr(
                    "Melhore a eficiência da sua rede.",
                    "Improve your network's efficiency.",
                ),
                GameMode::Creative => tr(
                    "Construa sua cidade sem limites.",
                    "Build your city without limits.",
                ),
            };
            label(p, desc, 24., INK, LayoutAnchor::Fixed(Vec2::new(0., -120.)));
            p.spawn((
                LayoutAnchor::Fixed(Vec2::new(0., -270.)),
                Transform::from_xyz(0., 0., 50.),
                Visibility::default(),
            ))
            .with_children(|p| {
                for (point, size) in [
                    (Vec2::new(0., -20.), Vec2::new(27., 180.)),
                    (Vec2::new(0., 75.), Vec2::new(88., 27.)),
                ] {
                    p.spawn((
                        Mesh2d(assets.square.clone()),
                        MeshMaterial2d(assets.selection_accent.clone()),
                        Transform::from_xyz(point.x, point.y, 0.).with_scale(size.extend(1.)),
                    ));
                }
                for (radius, material, z) in
                    [(45., &assets.ink, 0.2), (26., &assets.menu_background, 0.3)]
                {
                    p.spawn((
                        Mesh2d(assets.circle.clone()),
                        MeshMaterial2d(material.clone()),
                        Transform::from_xyz(0., -10., z).with_scale(Vec3::new(radius, radius, 1.)),
                    ));
                }
            });
            button(
                p,
                assets,
                "↑",
                SessionAction::ShowCities,
                LayoutAnchor::TopLeft(Vec2::new(45., -45.)),
                Vec2::splat(48.),
            );
        }
        MenuScreen::Options => {
            let rows = [
                (
                    tr("Idioma", "Language"),
                    tr("Português (Brasil)", "English").to_owned(),
                    SessionAction::CycleLanguage,
                ),
                (
                    tr("Modo Noturno", "Night mode"),
                    if appearance.night { "✓" } else { "×" }.into(),
                    SessionAction::ToggleNight,
                ),
                (
                    tr("Modo Daltônico", "Colourblind mode"),
                    if appearance.alternative_lines {
                        "✓"
                    } else {
                        "×"
                    }
                    .into(),
                    SessionAction::ToggleLineColors,
                ),
                (
                    tr("Áudio", "Audio"),
                    match audio.mode {
                        crate::application::settings::AudioMode::Music => tr("Música", "Music"),
                        crate::application::settings::AudioMode::Minimal => tr("Mínimo", "Minimal"),
                        crate::application::settings::AudioMode::Silent => {
                            tr("Silencioso", "Silent")
                        }
                    }
                    .into(),
                    SessionAction::CycleAudioMode,
                ),
                (
                    tr("Volume", "Volume"),
                    format!("{}%", (audio.gain() * 100.).round()),
                    SessionAction::VolumeUp,
                ),
                (
                    tr("Vibração", "Vibration"),
                    if preferences.vibration { "✓" } else { "×" }.into(),
                    SessionAction::ToggleVibration,
                ),
                (
                    tr("Desativar Transições", "Disable transitions"),
                    if preferences.reduced_motion {
                        "✓"
                    } else {
                        "×"
                    }
                    .into(),
                    SessionAction::ToggleTransitions,
                ),
            ];
            for (index, (name, value, action)) in rows.into_iter().enumerate() {
                let y = 226. - index as f32 * 60.;
                let e = label(p, name, 26., INK, LayoutAnchor::Fixed(Vec2::new(-27., y)));
                p.commands()
                    .entity(e)
                    .insert(bevy::sprite::Anchor::CENTER_RIGHT);
                if matches!(
                    action,
                    SessionAction::ToggleNight
                        | SessionAction::ToggleLineColors
                        | SessionAction::ToggleVibration
                        | SessionAction::ToggleTransitions
                ) {
                    option_toggle(p, assets, action, Vec2::new(40., y), value == "✓");
                    continue;
                }
                bold_label(
                    p,
                    assets,
                    value,
                    27.,
                    INK,
                    LayoutAnchor::Fixed(Vec2::new(170., y)),
                );
                let previous = match action {
                    SessionAction::VolumeUp => SessionAction::VolumeDown,
                    SessionAction::CycleAudioMode => SessionAction::PreviousAudioMode,
                    _ => action,
                };
                option_arrow(p, assets, previous, Vec2::new(25., y), false);
                option_arrow(p, assets, action, Vec2::new(320., y), true);
            }
            button(
                p,
                assets,
                "↑",
                SessionAction::CloseOptions,
                LayoutAnchor::TopLeft(Vec2::new(45., -45.)),
                Vec2::splat(48.),
            );
            block_button(
                p,
                assets,
                tr("Guia", "Guide"),
                SessionAction::OpenGuide,
                Vec2::new(400., -265.),
                BlockStyle {
                    size: 32.,
                    selected: false,
                    arrow: f32::NAN,
                },
            );
        }
        MenuScreen::Daily => {
            bold_label(
                p,
                assets,
                tr("Diário", "Daily"),
                64.,
                INK,
                LayoutAnchor::Fixed(Vec2::new(0., 180.)),
            );
            label(
                p,
                tr("Londres · desafio da data", "London · today's challenge"),
                24.,
                INK,
                LayoutAnchor::Fixed(Vec2::new(0., 70.)),
            );
            label(
                p,
                tr(
                    "Primeiro resultado do dia; repetições preservam o placar local.",
                    "The first result counts; replays preserve the local score.",
                ),
                17.,
                MUTED,
                LayoutAnchor::Fixed(Vec2::new(0., -240.)),
            );
            label(
                p,
                daily.date_label(),
                22.,
                INK,
                LayoutAnchor::Fixed(Vec2::new(0., 20.)),
            );
            if let Some(score) = daily.results.get(&daily.date) {
                label(
                    p,
                    format!(
                        "{} {score}",
                        tr("Resultado oficial local:", "Official local result:")
                    ),
                    20.,
                    INK,
                    LayoutAnchor::Fixed(Vec2::new(0., -180.)),
                );
            }
            block_button(
                p,
                assets,
                if daily.results.contains_key(&daily.date) {
                    tr("Repetir", "Replay")
                } else {
                    tr("Competir", "Compete")
                },
                SessionAction::StartDaily,
                Vec2::new(0., -70.),
                BlockStyle {
                    size: 56.,
                    selected: false,
                    arrow: 0.,
                },
            );
            button(
                p,
                assets,
                "↑",
                SessionAction::ShowHome,
                LayoutAnchor::TopLeft(Vec2::new(45., -45.)),
                Vec2::splat(48.),
            );
        }
    }
}

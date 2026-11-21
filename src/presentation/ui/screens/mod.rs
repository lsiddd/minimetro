//! Screen selection and construction, independent of layout and input handling.
use super::*;
mod game_over;
mod gameplay;
mod guide;
mod menu;
mod statistics;
mod upgrade;

#[derive(Default)]
pub(super) struct UiMemory {
    editor: Option<(
        crate::game::creative::EditorTool,
        crate::game::stations::Shape,
        bool,
    )>,
    city: Option<crate::game::maps::CityMap>,
}

type UiContext<'w> = (
    Res<'w, SessionStatus>,
    Res<'w, crate::game::progression::WeeklyProgress>,
    Res<'w, crate::game::maps::MapSelection>,
    Res<'w, crate::game::modes::ModeSelection>,
    Res<'w, crate::game::creative::CreativeEditor>,
    Res<'w, crate::game::passengers::PassengerDemand>,
    Res<'w, crate::application::settings::AudioSettings>,
    Res<'w, crate::application::settings::Appearance>,
    Res<'w, crate::application::guide::Guide>,
    Res<'w, crate::game::records::Records>,
    Res<'w, crate::game::statistics::SessionHistory>,
    Res<'w, crate::application::statistics::StatisticsView>,
);
type NavigationContext<'w> = (
    Res<'w, GameResult>,
    Res<'w, crate::presentation::layout::HudLayout>,
    Res<'w, crate::application::session::MenuFlow>,
    Res<'w, crate::application::settings::UserPreferences>,
    Res<'w, crate::application::session::daily::DailyChallenge>,
    Res<'w, crate::application::session::PersistenceRecovery>,
    Res<'w, crate::game::records::AchievementProgress>,
);
pub(super) fn build_ui(
    mut commands: Commands,
    state: Res<State<GameState>>,
    status: UiContext,
    navigation: NavigationContext,
    assets: Res<UiAssets>,
    old: Query<Entity, With<UiRoot>>,
    mut memory: Local<UiMemory>,
) {
    let (
        status,
        weekly,
        maps,
        modes,
        editor,
        demand,
        audio,
        appearance,
        guide,
        records,
        history,
        statistics_view,
    ) = status;
    let (result, hud_layout, flow, preferences, daily, recovery, achievements) = navigation;
    let settings = (editor.tool, editor.shape, demand.enabled);
    let editor_changed =
        modes.active == crate::game::modes::GameMode::Creative && memory.editor != Some(settings);
    memory.editor = Some(settings);
    let slide = if *state.get() == GameState::Menu
        && !state.is_changed()
        && memory.city.is_some_and(|city| city != maps.selected)
    {
        if memory.city.unwrap().next() == maps.selected {
            1.
        } else {
            -1.
        }
    } else {
        0.
    };
    memory.city = Some(maps.selected);
    if !state.is_changed()
        && !(weekly.is_changed() && *state.get() == GameState::Upgrade)
        && !hud_layout.is_changed()
        && !flow.is_changed()
        && !preferences.is_changed()
        && !daily.is_changed()
        && !recovery.is_changed()
        && !achievements.is_changed()
        && !maps.is_changed()
        && !modes.is_changed()
        && !audio.is_changed()
        && !appearance.is_changed()
        && !guide.is_changed()
        && !statistics_view.is_changed()
        && !(records.is_changed() && matches!(state.get(), GameState::Menu | GameState::GameOver))
        && !editor_changed
        && !old.is_empty()
    {
        return;
    }
    for e in &old {
        commands.entity(e).despawn();
    }
    if *state.get() == GameState::Photo {
        return;
    }
    commands
        .spawn((UiRoot, Transform::default(), Visibility::default()))
        .with_children(|p| {
            if matches!(
                state.get(),
                GameState::Paused | GameState::GameOver | GameState::Guide | GameState::Statistics
            ) {
                button(
                    p,
                    &assets,
                    if audio.enabled { "SOM" } else { "MUDO" },
                    SessionAction::ToggleAudio,
                    LayoutAnchor::TopRight(Vec2::new(-62., -100.)),
                    Vec2::new(104., 36.),
                );
                button(
                    p,
                    &assets,
                    if appearance.night { "DIA" } else { "NOITE" },
                    SessionAction::ToggleNight,
                    LayoutAnchor::TopRight(Vec2::new(-62., -145.)),
                    Vec2::new(104., 36.),
                );
                button(
                    p,
                    &assets,
                    if appearance.alternative_lines {
                        "CORES II"
                    } else {
                        "CORES I"
                    },
                    SessionAction::ToggleLineColors,
                    LayoutAnchor::TopRight(Vec2::new(-62., -235.)),
                    Vec2::new(104., 36.),
                );
                if weekly.offers.is_none()
                    && !matches!(state.get(), GameState::Guide | GameState::Statistics)
                {
                    button(
                        p,
                        &assets,
                        "GUIA",
                        SessionAction::OpenGuide,
                        LayoutAnchor::TopRight(Vec2::new(-62., -190.)),
                        Vec2::new(104., 36.),
                    );
                }
                if matches!(
                    state.get(),
                    GameState::Playing | GameState::Paused | GameState::GameOver
                ) {
                    button(
                        p,
                        &assets,
                        "FOTO",
                        SessionAction::TakePhoto,
                        LayoutAnchor::TopRight(Vec2::new(-62., -280.)),
                        Vec2::new(104., 36.),
                    );
                    button(
                        p,
                        &assets,
                        "GIF",
                        SessionAction::ExportTimelapse,
                        LayoutAnchor::TopRight(Vec2::new(-62., -370.)),
                        Vec2::new(104., 36.),
                    );
                }
                if status.started
                    && weekly.offers.is_none()
                    && matches!(
                        state.get(),
                        GameState::Playing | GameState::Paused | GameState::GameOver
                    )
                {
                    button(
                        p,
                        &assets,
                        "DADOS",
                        SessionAction::OpenStatistics,
                        LayoutAnchor::TopRight(Vec2::new(-62., -325.)),
                        Vec2::new(104., 36.),
                    );
                }
            }
            if !matches!(state.get(), GameState::Playing | GameState::Paused) {
                let notice = label(p, "", 12., MUTED, LayoutAnchor::Bottom(Vec2::new(0., 38.)));
                p.commands().entity(notice).insert(DynamicText::PhotoNotice);
            }
            match state.get() {
                GameState::Photo => {}
                GameState::Statistics => {
                    statistics::draw(p, &assets, &history, &statistics_view, preferences.language)
                }
                GameState::Guide => guide::draw(p, &assets, &guide),
                GameState::Menu => menu::draw(
                    p,
                    &assets,
                    menu::Data {
                        status: &status,
                        result: &result,
                        maps: &maps,
                        modes: &modes,
                        records: &records,
                        flow: &flow,
                        preferences: &preferences,
                        audio: &audio,
                        appearance: &appearance,
                        daily: &daily,
                        recovery: &recovery,
                        achievements: &achievements,
                        slide,
                    },
                ),
                GameState::Upgrade => upgrade::draw(p, &assets, &weekly, &modes),
                GameState::GameOver => game_over::draw(
                    p,
                    &assets,
                    game_over::Data {
                        result: &result,
                        maps: &maps,
                        modes: &modes,
                        records: &records,
                        preferences: &preferences,
                    },
                ),
                GameState::Playing | GameState::Paused => gameplay::draw(
                    p,
                    &assets,
                    gameplay::Data {
                        state: &state,
                        modes: &modes,
                        editor: &editor,
                        demand: &demand,
                        preferences: &preferences,
                        layout: *hud_layout,
                    },
                ),
            }
        });
}

//! UI contracts are checked without opening a window or requiring a GPU.
use super::*;
use crate::application::session::{MenuFlow, MenuScreen};
pub(crate) fn assert_tunnel_label(world: &mut World, expected: &str) {
    let labels = world
        .query::<(&DynamicText, &Text2d)>()
        .iter(world)
        .filter(|(kind, _)| matches!(kind, DynamicText::Tunnels))
        .map(|(_, label)| label.0.as_str())
        .collect::<Vec<_>>();
    assert_eq!(labels, vec![expected]);
}
fn fixture() -> App {
    let mut app = crate::build_seeded_headless_app(42);
    app.init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<ColorMaterial>>()
        .init_resource::<Assets<Font>>()
        .init_resource::<ThemeMaterials>()
        .init_resource::<crate::presentation::palette::LineMaterials>()
        .init_resource::<crate::presentation::layout::HudLayout>()
        .add_systems(Startup, setup_assets)
        .add_systems(Update, (build_ui, localization::localize).chain());
    app.update();
    app
}
fn actions(app: &mut App) -> Vec<SessionAction> {
    app.world_mut()
        .query::<&UiButton>()
        .iter(app.world())
        .map(|button| button.action)
        .collect()
}
#[test]
fn paused_and_game_over_buttons_restart_the_current_session() {
    let mut app = fixture();
    for state in [GameState::Paused, GameState::GameOver] {
        app.world_mut()
            .resource_mut::<NextState<GameState>>()
            .set(state);
        app.update();
        let buttons = actions(&mut app);
        assert!(buttons.contains(&SessionAction::RestartCurrent));
        assert!(!buttons.contains(&SessionAction::NewGame));
    }
}

#[test]
fn planning_controls_stay_on_screen_and_leave_the_centre_editable() {
    use crate::presentation::layout::HudLayout;
    let mut app = fixture();
    app.world_mut().write_message(SessionAction::NewGame);
    app.update();
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Paused);
    for size in [
        Vec2::new(320., 568.),
        Vec2::new(640., 360.),
        Vec2::new(1280., 800.),
    ] {
        let layout = HudLayout::from_viewport(size);
        app.world_mut().insert_resource(layout);
        app.update();
        let world = app.world_mut();
        let mut primary = Vec::new();
        let mut bounds = Vec::new();
        for (button, anchor) in world.query::<(&UiButton, &LayoutAnchor)>().iter(world) {
            let half = layout.half_size;
            let center = match *anchor {
                LayoutAnchor::Bottom(offset) => {
                    primary.push(button.action);
                    Vec2::new(half.x, 0.) + offset
                }
                LayoutAnchor::TopRight(offset) => size + offset,
                LayoutAnchor::TopLeft(offset) => Vec2::new(0., size.y) + offset,
                LayoutAnchor::Center(offset) => half + offset,
                LayoutAnchor::Fixed(_) => panic!("Unexpected centred planning control"),
            };
            let rect = Rect::from_center_size(center, button.size);
            assert!(
                rect.min.cmpge(Vec2::ZERO).all() && rect.max.cmple(size).all(),
                "{:?} outside {size:?}: {rect:?}",
                button.action
            );
            assert!(
                !rect.contains(half),
                "{:?} covers the map centre",
                button.action
            );
            for (other, other_rect) in &bounds {
                assert!(
                    rect.intersect(*other_rect).is_empty(),
                    "{:?} overlaps {other:?} on {size:?}",
                    button.action
                );
            }
            bounds.push((button.action, rect));
        }
        assert_eq!(primary.len(), 4);
        for action in [
            SessionAction::Resume,
            SessionAction::RestartCurrent,
            SessionAction::OpenOptions,
            SessionAction::Menu,
        ] {
            assert!(primary.contains(&action));
        }
    }
}

#[test]
fn home_city_modes_and_options_are_distinct_navigable_surfaces() {
    let mut app = fixture();
    let home = actions(&mut app);
    assert!(home.contains(&SessionAction::ShowCities));
    assert!(home.contains(&SessionAction::ShowDaily));
    assert!(home.contains(&SessionAction::OpenOptions));
    assert!(!home.contains(&SessionAction::NewGame));
    app.world_mut().resource_mut::<MenuFlow>().screen = MenuScreen::Cities;
    app.update();
    let cities = actions(&mut app);
    assert!(cities.contains(&SessionAction::NewGame));
    assert!(cities.contains(&SessionAction::ShowModes));
    app.world_mut().resource_mut::<MenuFlow>().screen = MenuScreen::Modes;
    app.update();
    let modes = actions(&mut app);
    assert!(modes.contains(&SessionAction::SelectMode(
        crate::game::modes::GameMode::Normal
    )));
    assert!(modes.contains(&SessionAction::SelectMode(
        crate::game::modes::GameMode::Creative
    )));
    app.world_mut().resource_mut::<MenuFlow>().screen = MenuScreen::Options;
    app.world_mut()
        .resource_mut::<crate::application::settings::UserPreferences>()
        .language = crate::application::settings::Language::English;
    app.update();
    let texts = app
        .world_mut()
        .query::<&Text2d>()
        .iter(app.world())
        .map(|text| text.0.clone())
        .collect::<Vec<_>>();
    assert!(texts.iter().any(|text| text == "Night mode"));
    assert!(texts.iter().any(|text| text == "Disable transitions"));
    assert!(!texts.iter().any(|text| text == "Modo Noturno"));
}

#[test]
fn statistics_translates_metrics_values_and_day_range_in_both_directions() {
    use crate::{
        application::settings::{Language, UserPreferences},
        game::statistics::{DaySample, SessionHistory},
    };
    let mut app = fixture();
    app.world_mut().resource_mut::<SessionHistory>().days = vec![DaySample {
        day: 4,
        ..default()
    }];
    app.world_mut()
        .resource_mut::<crate::application::statistics::StatisticsView>()
        .enabled
        .fill(false);
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Statistics);
    for (lang, expected) in [
        (
            Language::English,
            [
                "NETWORK STATISTICS",
                "AVERAGE TRIP DISTANCE",
                "AVERAGE TRIP DISTANCE · 0.0",
                "Days 4–4 · last day partial · independent scales",
                "Select a metric",
                "BACK",
            ],
        ),
        (
            Language::Portuguese,
            [
                "DADOS DA REDE",
                "DISTÂNCIA MÉDIA DE VIAGEM",
                "DISTÂNCIA MÉDIA DE VIAGEM · 0.0",
                "Dias 4–4 · último dia parcial · escalas independentes",
                "Selecione uma métrica",
                "VOLTAR",
            ],
        ),
    ] {
        app.world_mut().resource_mut::<UserPreferences>().language = lang;
        app.update();
        app.update();
        let world = app.world_mut();
        let texts = world
            .query::<&Text2d>()
            .iter(world)
            .map(|t| t.0.as_str())
            .collect::<Vec<_>>();
        for value in expected {
            assert!(texts.contains(&value), "{value} missing from {texts:?}");
        }
    }
}

#[test]
fn options_volume_buttons_have_separate_click_targets() {
    let mut app = fixture();
    app.world_mut().resource_mut::<MenuFlow>().screen = MenuScreen::Options;
    app.update();
    let targets = app
        .world_mut()
        .query::<(&UiButton, &LayoutAnchor)>()
        .iter(app.world())
        .filter_map(|(button, anchor)| {
            let LayoutAnchor::Fixed(point) = anchor else {
                return None;
            };
            matches!(
                button.action,
                SessionAction::VolumeDown | SessionAction::VolumeUp
            )
            .then_some((button.action, *point, button.size))
        })
        .collect::<Vec<_>>();
    assert_eq!(targets.len(), 2);
    let (_, a, a_size) = targets[0];
    let (_, b, b_size) = targets[1];
    assert!((a.x - b.x).abs() > (a_size.x + b_size.x) * 0.5);
}
#[test]
fn weekly_receipt_exposes_acknowledgement_before_the_two_equipment_choices() {
    let mut app = fixture();
    app.world_mut().write_message(SessionAction::NewGame);
    app.update();
    app.update();
    app.world_mut()
        .resource_mut::<crate::game::state::GameClock>()
        .elapsed = crate::game::progression::WEEK_SECONDS;
    app.world_mut().run_schedule(FixedUpdate);
    app.update();
    app.update();
    assert!(
        app.world_mut()
            .query::<&Text2d>()
            .iter(app.world())
            .any(|text| text.0 == "Semana 2")
    );
    let receipt = actions(&mut app);
    assert!(receipt.contains(&SessionAction::AcknowledgeLocomotive));
    assert!(!receipt.contains(&SessionAction::ChooseUpgrade(0)));
    app.world_mut()
        .write_message(SessionAction::AcknowledgeLocomotive);
    app.update();
    app.update();
    let choice = actions(&mut app);
    assert!(!choice.contains(&SessionAction::AcknowledgeLocomotive));
    assert!(choice.contains(&SessionAction::ChooseUpgrade(0)));
    assert!(choice.contains(&SessionAction::ChooseUpgrade(1)));
}

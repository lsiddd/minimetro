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
    {
        let mut weekly = app
            .world_mut()
            .resource_mut::<crate::game::progression::WeeklyProgress>();
        weekly.week = 1;
        weekly.locomotive_pending = true;
        weekly.offers = Some([
            crate::game::progression::Upgrade::Carriage,
            crate::game::progression::Upgrade::Tunnels,
        ]);
    }
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Upgrade);
    app.update();
    app.update();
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

mod support {
    pub mod campaign;
}
use mini_metro::{
    application::session::SessionAction,
    game::{random::SessionSeed, stations::Station},
};
use support::campaign::{self, Config};

#[test]
fn startup_honors_explicit_fixture_resources_after_selecting_a_seed() {
    use mini_metro::game::{passengers::PassengerDemand, progression::WeeklyProgress};
    let mut app = mini_metro::build_seeded_headless_app(42);
    let mut demand = PassengerDemand::seeded(1);
    demand.enabled = false;
    let weekly = WeeklyProgress::seeded(1);
    let expected = ron::to_string(&weekly).unwrap();
    app.insert_resource(demand).insert_resource(weekly);
    app.update();
    assert!(!app.world().resource::<PassengerDemand>().enabled);
    assert_eq!(
        ron::to_string(app.world().resource::<WeeklyProgress>()).unwrap(),
        expected
    );
}

#[test]
fn session_seed_survives_restart_and_changes_the_generated_city() {
    fn city(app: &mut bevy::app::App) -> Vec<(u32, u32)> {
        app.world_mut()
            .query::<&Station>()
            .iter(app.world())
            .map(|s| (s.position.x.to_bits(), s.position.y.to_bits()))
            .collect()
    }
    let mut app = campaign::fixture(42);
    app.world_mut().write_message(SessionAction::NewGame);
    app.update();
    app.update();
    let first = city(&mut app);
    app.world_mut().write_message(SessionAction::NewGame);
    app.update();
    app.update();
    assert_eq!(city(&mut app), first);
    assert_eq!(
        *app.world().resource::<SessionSeed>(),
        SessionSeed(Some(42))
    );
    app.world_mut().insert_resource(SessionSeed(Some(7)));
    app.world_mut().write_message(SessionAction::NewGame);
    app.update();
    app.update();
    assert_ne!(city(&mut app), first);
}

#[test]
fn campaigns_replay_the_same_actions_and_semantic_state() {
    let root = std::env::temp_dir().join(format!("minimetro-regression-{}", std::process::id()));
    let a = campaign::run(Config {
        seed: 42,
        steps: 6000,
        artifacts: root.join("a"),
    });
    let b = campaign::run(Config {
        seed: 42,
        steps: 6000,
        artifacts: root.join("b"),
    });
    assert_eq!(a.signature, b.signature);
    assert_eq!(a.updates, b.updates);
    assert!(a.checkpoints > 0 && a.frozen_checks >= 3 && a.edits > 0 && a.delivered > 0);
    assert_eq!(
        std::fs::read(root.join("a/actions.log")).unwrap(),
        std::fs::read(root.join("b/actions.log")).unwrap()
    );
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn conservation_check_detects_a_lost_passenger() {
    let mut app = campaign::fixture(42);
    app.world_mut()
        .resource_mut::<mini_metro::game::passengers::PassengerStats>()
        .generated = 1;
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || campaign::assert_invariants(app.world_mut())
        ))
        .is_err()
    );
}

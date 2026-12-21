//! Synthetic fixtures. No volunteer scores or personal settings are read or written.
use super::*;
use crate::game::{
    passengers::{Passenger, StationQueue},
    state::{OVERCROWDING_DEFEAT_SECONDS, Overcrowding},
    stations::Shape,
};
use std::{
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "synthetic-metro-human-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn app(&self) -> App {
        let mut app = crate::build_seeded_headless_app(42);
        configure(
            &mut app,
            HumanAttempt::reserve(&self.0, "p001", FIRST).unwrap(),
        );
        app.update();
        app.update();
        app
    }
    fn rows(&self) -> Vec<Value> {
        fs::read_to_string(self.0.join("p001/890001.jsonl"))
            .unwrap()
            .lines()
            .map(|s| serde_json::from_str(s).unwrap())
            .collect()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn overflow(app: &mut App) {
    let world = app.world_mut();
    world.resource_mut::<PassengerStats>().delivered = 37;
    let (mut queue, mut pressure) = world
        .query::<(&mut StationQueue, &mut Overcrowding)>()
        .iter_mut(world)
        .next()
        .unwrap();
    let waiting = queue.capacity + 1;
    queue
        .passengers
        .extend(std::iter::repeat_n(Passenger::new(Shape::Square), waiting));
    pressure.seconds = OVERCROWDING_DEFEAT_SECONDS;
    world.run_schedule(FixedUpdate);
    assert!(world.resource::<GameResult>().station.is_some());
}
fn act(app: &mut App, action: SessionAction) {
    app.world_mut().write_message(action);
    app.update();
    app.update();
}

#[test]
fn human_panel_records_the_engine_score_only_at_first_natural_overcrowding() {
    let d = Fixture::new();
    let mut app = d.app();
    assert_eq!(d.rows()[1]["event"], "started");
    overflow(&mut app);
    let r = d.rows();
    assert_eq!(r.len(), 3);
    assert_eq!(r[0]["participant"], "p001");
    assert_eq!(r[0]["rules"], RULES_VERSION);
    assert_eq!(r[0]["seed"], FIRST);
    assert_eq!(r[2]["cause"], "overcrowding");
    assert_eq!(r[2]["score"], 37);
    act(&mut app, SessionAction::RestartCurrent);
    assert_eq!(d.rows(), r);
    assert!(HumanAttempt::reserve(&d.0, "p001", FIRST).is_err());
    assert_eq!(d.rows(), r);
}

#[test]
fn human_panel_excludes_restarts_early_exits_and_wrong_conditions() {
    let d = Fixture::new();
    let mut app = d.app();
    act(&mut app, SessionAction::Pause);
    act(&mut app, SessionAction::RestartCurrent);
    overflow(&mut app);
    assert_eq!(d.rows().len(), 3);
    assert_eq!(d.rows()[2]["event"], "restarted");

    let d = Fixture::new();
    let mut app = d.app();
    app.world_mut().write_message(AppExit::Success);
    app.update();
    assert_eq!(d.rows()[2]["event"], "interrupted");

    let d = Fixture::new();
    let mut app = d.app();
    app.world_mut().resource_mut::<ScoreScope>().daily = Some(15);
    overflow(&mut app);
    assert_eq!(d.rows()[2]["event"], "invalid_conditions");
}

#[test]
fn human_panel_rejects_unassigned_maps_and_identifiable_names() {
    let d = Fixture::new();
    assert!(HumanAttempt::reserve(&d.0, "p001", 42).is_err());
    for id in ["Name", "../p001", "p1234567", "p12", "p١٢٣"] {
        assert!(HumanAttempt::reserve(&d.0, id, FIRST).is_err());
    }
}

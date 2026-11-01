use metro_sim::{build_seeded_headless_app, game::snapshot::Snapshot};

fn captured() -> serde_json::Value {
    let mut app = build_seeded_headless_app(42);
    app.update();
    serde_json::to_value(Snapshot::capture(app.world_mut())).unwrap()
}

#[test]
fn public_ids_are_unique_nonzero_and_below_allocator() {
    let valid = captured();
    let snapshot: Snapshot = serde_json::from_value(valid.clone()).unwrap();
    snapshot.validate().unwrap();
    for kind in 0..3 {
        let mut value = valid.clone();
        match kind {
            0 => value["stations"][0]["object_id"] = 0.into(),
            1 => value["stations"][1]["object_id"] = value["stations"][0]["object_id"].clone(),
            _ => value["object_ids"]["next_id"] = 1.into(),
        }
        let snapshot: Snapshot = serde_json::from_value(value).unwrap();
        assert!(snapshot.validate().is_err());
    }
}

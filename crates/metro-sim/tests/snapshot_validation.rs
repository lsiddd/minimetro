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

#[test]
fn an_unreachable_weekly_receipt_or_invalid_rescue_window_cannot_be_restored() {
    let valid = captured();
    for (field, value) in [
        ("locomotive_pending", true.into()),
        ("grace_remaining", 10.into()),
        (
            "pending_upgrades",
            serde_json::json!(["Carriage", "Tunnels"]),
        ),
    ] {
        let mut snapshot = valid.clone();
        snapshot["weekly"][field] = value;
        let snapshot: Snapshot = serde_json::from_value(snapshot).unwrap();
        assert!(
            snapshot.validate().is_err(),
            "accepted invalid weekly {field}"
        );
    }
}

#[test]
fn a_snapshot_accounts_for_stock_across_the_entire_fleet() {
    use bevy::prelude::*;
    use metro_sim::game::{
        fleet::{Fleet, RollingStock},
        geometry::TrackPath,
        passengers::{Onboard, TRAIN_CAPACITY},
        simulation::{RailLeg, Train},
        stations::Station,
    };
    let mut app = build_seeded_headless_app(42);
    app.update();
    let world = app.world_mut();
    let stations: Vec<_> = world
        .query::<(Entity, &Station)>()
        .iter(world)
        .map(|(entity, station)| (entity, station.position))
        .take(2)
        .collect();
    let [(from, a), (to, b)] = stations[..] else {
        panic!("expected two opening stations")
    };
    for _ in 0..2 {
        world.spawn((
            Train {
                track_revision: 0,
                line: 0,
                direction: 1,
                distance: 0.,
                dwell: 0.,
            },
            RailLeg {
                from,
                to,
                path: TrackPath::between(a, b),
            },
            RollingStock { carriages: 1 },
            Onboard {
                capacity: 2 * TRAIN_CAPACITY,
                ..default()
            },
        ));
    }
    world.resource_mut::<Fleet>().carriages = 2;
    Snapshot::capture(world).validate().unwrap();
    world.resource_mut::<Fleet>().carriages = 1;
    assert!(Snapshot::capture(world).validate().is_err());
    world.resource_mut::<Fleet>().carriages = 2;
    world.resource_mut::<Fleet>().locomotives = 1;
    assert!(Snapshot::capture(world).validate().is_err());
}

use crate::game::testing::{accept_requests, unload};
// Stock and rider conservation across real deferred transfers.
use super::*;
use crate::{
    application::session::SessionPlugin,
    game::{
        fleet::{FleetCommand, FleetPlugin, FleetUsage},
        passengers::{Passenger, PassengerDemand, PassengersPlugin},
        simulation::SimulationPlugin,
        state::GameStatePlugin,
        stations::{CityGenerator, Shape},
        terrain::Terrain,
    },
};

use bevy::{state::app::StatesPlugin, time::TimeUpdateStrategy};
use std::time::Duration;
fn fixture() -> (App, [Entity; 4], Entity, Entity) {
    let mut app = App::new();
    app.add_plugins((
        crate::test_support::minimal_plugins(),
        StatesPlugin,
        bevy::input::InputPlugin,
        GameStatePlugin,
        SimulationPlugin,
        PassengersPlugin,
        SessionPlugin,
        FleetPlugin,
        TransfersPlugin,
    ))
    .init_resource::<Network>()
    .add_plugins((
        crate::presentation::interaction::InteractionPlugin,
        crate::presentation::keyboard::KeyboardActionsPlugin,
    ))
    .init_resource::<CityGenerator>()
    .init_resource::<Terrain>()
    .insert_state(GameState::Playing)
    .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
        1.0 / 60.0,
    )));
    app.world_mut().resource_mut::<PassengerDemand>().enabled = false;
    app.world_mut().resource_mut::<Fleet>().carriages = 1;
    let ids = [
        (Shape::Circle, Vec2::ZERO),
        (Shape::Triangle, Vec2::new(130.0, 0.0)),
        (Shape::Square, Vec2::new(260.0, 0.0)),
        (Shape::Star, Vec2::new(130.0, 130.0)),
    ]
    .map(|(shape, position)| app.world_mut().spawn(Station { shape, position }).id());
    app.world_mut().resource_mut::<Network>().lines[0].stops = ids[..3].to_vec();
    app.world_mut().resource_mut::<Network>().lines[1].stops = vec![ids[1], ids[3]];
    run(&mut app, 3);
    app.world_mut().write_message(FleetCommand::Attach(0));
    run(&mut app, 2);
    let world = app.world_mut();
    let mut q = world.query::<(Entity, &Train)>();
    let source = q.iter(world).find(|(_, t)| t.line == 0).unwrap().0;
    let target = q.iter(world).find(|(_, t)| t.line == 1).unwrap().0;
    (app, ids, source, target)
}
fn run(app: &mut App, frames: usize) {
    for _ in 0..frames {
        app.update();
    }
}
fn load(app: &mut App, station: Entity) {
    app.world_mut()
        .get_mut::<StationQueue>(station)
        .unwrap()
        .passengers
        .extend([Passenger::new(Shape::Square); 12]);
    app.world_mut().resource_mut::<PassengerStats>().generated = 12;
    for _ in 0..900 {
        app.update();
        let world = app.world_mut();
        if world
            .query::<(&Train, &Onboard)>()
            .iter(world)
            .any(|(t, o)| t.line == 0 && t.distance > 0.001 && o.passengers.len() == 12)
        {
            return;
        }
    }
    panic!("Train did not load its twelve owned passengers and depart");
}
fn conserved(app: &mut App) {
    let world = app.world_mut();
    let queued: usize = world
        .query::<&StationQueue>()
        .iter(world)
        .map(|q| q.passengers.len())
        .sum();
    let riding: usize = world
        .query::<&Onboard>()
        .iter(world)
        .map(|q| q.passengers.len())
        .sum();
    let stats = world.resource::<PassengerStats>();
    assert_eq!(stats.generated, stats.delivered + (queued + riding) as u64);
    assert!(
        world
            .query::<&Onboard>()
            .iter(world)
            .all(|p| p.passengers.len() <= p.capacity)
    );
    let vehicles = world.query::<&Train>().iter(world).count();
    let carriages: usize = world
        .query::<&RollingStock>()
        .iter(world)
        .map(|s| s.carriages)
        .sum();
    assert!(vehicles <= world.resource::<Fleet>().locomotives);
    assert!(carriages <= world.resource::<Fleet>().carriages);
}
fn finish(app: &mut App, source: Entity) {
    for _ in 0..900 {
        app.update();
        conserved(app);
        if app.world().get::<PendingTransfer>(source).is_none() {
            return;
        }
    }
    panic!("Transfer did not finish");
}

#[test]
fn an_empty_moving_locomotive_reaches_its_source_platform_before_transferring() {
    use crate::game::{
        commands::{ActionPlan, GameCommand, apply_plan, object_id, sync_object_ids},
        simulation::TrainArrived,
    };

    let (mut app, [a, b, _, d], source, _) = fixture();
    for _ in 0..600 {
        app.update();
        let train = app.world().get::<Train>(source).unwrap();
        if train.distance > 20. {
            break;
        }
    }
    let world = app.world_mut();
    let leg = world.get::<RailLeg>(source).unwrap();
    assert_eq!((leg.from, leg.to), (a, b));
    assert!(world.get::<Train>(source).unwrap().distance > 20.);
    assert!(world.get::<TrainMotion>(source).unwrap().speed > 1.);
    assert!(world.get::<Onboard>(source).unwrap().passengers.is_empty());
    sync_object_ids(world);
    let plan = ActionPlan {
        actions: vec![GameCommand::MoveTrainTo {
            train: object_id(world, source).unwrap(),
            line: 1,
            from: object_id(world, b).unwrap(),
            to: object_id(world, d).unwrap(),
            fraction: 1.,
        }],
    };
    let mut arrivals = world
        .resource::<Messages<TrainArrived>>()
        .get_cursor_current();
    assert!(apply_plan(world, &plan).accepted);
    assert_eq!(world.get::<Train>(source).unwrap().line, 0);

    let mut arrived_at_source_platform = false;
    for _ in 0..600 {
        app.update();
        let world = app.world();
        arrived_at_source_platform |= arrivals
            .read(world.resource::<Messages<TrainArrived>>())
            .any(|arrival| arrival.train == source && arrival.station == b);
        if world.get::<Train>(source).unwrap().line == 1 {
            assert!(arrived_at_source_platform);
            assert!(world.get::<PendingTransfer>(source).is_none());
            conserved(&mut app);
            return;
        }
        assert!(world.get::<PendingTransfer>(source).is_some());
    }
    panic!("The source train never completed its transfer");
}

#[test]
fn loaded_locomotive_moves_only_after_unloading_and_keeps_its_carriage() {
    let (mut app, ids, source, _) = fixture();
    load(&mut app, ids[0]);
    app.world_mut()
        .write_message(VehicleCommand::MoveLocomotive {
            source,
            target: Some(RailPlacement {
                line: 1,
                from: ids[1],
                to: ids[3],
                distance: 40.0,
            }),
        });
    run(&mut app, 1);
    assert_eq!(app.world().get::<Train>(source).unwrap().line, 0);
    assert!(app.world().get::<PendingTransfer>(source).is_some());
    assert_eq!(
        app.world().get::<Onboard>(source).unwrap().passengers.len(),
        12
    );
    finish(&mut app, source);
    assert_eq!(app.world().get::<Train>(source).unwrap().line, 1);
    assert_eq!(
        app.world().get::<Onboard>(source).unwrap().passengers.len(),
        0
    );
    assert_eq!(
        app.world().get::<RollingStock>(source).unwrap().carriages,
        1
    );
    assert_eq!(
        app.world()
            .get::<StationQueue>(ids[1])
            .unwrap()
            .passengers
            .len(),
        12
    );
    conserved(&mut app);
}

#[test]
fn public_same_line_drop_waits_for_the_loaded_train_to_unload_at_its_next_stop() {
    use crate::game::commands::{ActionPlan, GameCommand, apply_plan, object_id, sync_object_ids};
    let (mut app, ids, source, _) = fixture();
    load(&mut app, ids[0]);
    sync_object_ids(app.world_mut());
    let world = app.world_mut();
    let old_distance = world.get::<Train>(source).unwrap().distance;
    let passengers = world.get::<Onboard>(source).unwrap().clone();
    let plan = ActionPlan {
        actions: vec![GameCommand::MoveTrainTo {
            train: object_id(world, source).unwrap(),
            line: 0,
            from: object_id(world, ids[2]).unwrap(),
            to: object_id(world, ids[1]).unwrap(),
            fraction: 0.6,
        }],
    };
    let normal = crate::game::modes::GameMode::Normal;
    let extreme = crate::game::modes::GameMode::Extreme;
    world
        .resource_mut::<crate::game::modes::ModeSelection>()
        .active = extreme;
    assert!(!apply_plan(world, &plan).accepted);
    world
        .resource_mut::<crate::game::modes::ModeSelection>()
        .active = normal;
    let outcome = apply_plan(world, &plan);
    assert!(outcome.accepted, "{outcome:?}");
    assert!(!apply_plan(world, &plan).accepted);
    assert_eq!(world.get::<Train>(source).unwrap().distance, old_distance);
    assert_eq!(world.get::<RailLeg>(source).unwrap().from, ids[0]);
    assert_eq!(world.get::<Onboard>(source).unwrap(), &passengers);
    finish(&mut app, source);
    let world = app.world();
    let train = world.get::<Train>(source).unwrap();
    let leg = world.get::<RailLeg>(source).unwrap();
    assert_eq!(
        (train.line, leg.from, leg.to, train.direction),
        (0, ids[2], ids[1], -1)
    );
    assert_eq!(train.distance, leg.path.length() * 0.6);
    assert!(world.get::<Onboard>(source).unwrap().passengers.is_empty());
    assert_eq!(world.get::<RollingStock>(source).unwrap().carriages, 1);
    assert_eq!(
        world.get::<StationQueue>(ids[1]).unwrap().passengers.len(),
        12
    );
    conserved(&mut app);
}

#[test]
fn dropping_a_moving_train_on_its_current_or_next_directed_rail_cancels_the_move() {
    use crate::game::commands::{
        ActionPlan, GameCommand, apply_plan, object_id, public_action_mask, sync_object_ids,
        validate_plan,
    };
    let (mut app, [a, b, c, d], source, other) = fixture();
    load(&mut app, a);
    let world = app.world_mut();
    sync_object_ids(world);
    let source_id = object_id(world, source).unwrap();
    let mask = public_action_mask(world);
    let defaults = &mask
        .move_train
        .iter()
        .find(|m| m.train == source_id)
        .unwrap()
        .lines;
    assert!(!defaults.contains(&0));
    assert!(defaults.contains(&1));
    let initial_distance = world.get::<Train>(source).unwrap().distance;
    let initial_passengers = world.get::<Onboard>(source).unwrap().clone();
    // A→B is moving towards B→C. The two-station line B→D reflects towards D→B.
    for (train, line, from, to, fraction) in [
        (source, 0, a, b, 0.),
        (source, 0, a, b, 1.),
        (source, 0, b, c, 0.5),
        (other, 1, d, b, 1.),
    ] {
        let plan = ActionPlan {
            actions: vec![GameCommand::MoveTrainTo {
                train: object_id(world, train).unwrap(),
                line,
                from: object_id(world, from).unwrap(),
                to: object_id(world, to).unwrap(),
                fraction,
            }],
        };
        assert!(!validate_plan(world, &plan).accepted);
        assert_eq!(apply_plan(world, &plan).applied, 0);
        let path =
            crate::game::tracks::path_for(world.resource::<Network>(), line, from, to, |id| {
                world.get::<Station>(id).map(|station| station.position)
            })
            .unwrap();
        world.write_message(VehicleCommand::MoveLocomotive {
            source: train,
            target: Some(RailPlacement {
                line,
                from,
                to,
                distance: path.length() * fraction,
            }),
        });
        accept_requests(world);
        assert!(world.get::<PendingTransfer>(train).is_none());
    }
    assert_eq!(
        world.get::<Train>(source).unwrap().distance,
        initial_distance
    );
    assert_eq!(world.get::<Onboard>(source).unwrap(), &initial_passengers);

    // B→A is the reverse of the current segment, but this is a through station.
    let reverse = RailPlacement {
        line: 0,
        from: b,
        to: a,
        distance: 20.,
    };
    world.write_message(VehicleCommand::MoveLocomotive {
        source,
        target: Some(reverse),
    });
    accept_requests(world);
    assert!(
        matches!(world.get::<PendingTransfer>(source), Some(PendingTransfer::Locomotive(Some(t), _, _)) if *t == reverse)
    );
}

#[test]
fn staged_redraw_checks_the_physical_train_and_the_next_segment_of_the_edited_route() {
    use crate::game::commands::{
        ActionPlan, GameCommand, apply_plan, object_id, sync_object_ids, validate_plan,
    };
    let (mut app, [a, b, c, d], source, _) = fixture();
    let world = app.world_mut();
    sync_object_ids(world);
    let train = object_id(world, source).unwrap();
    let [pa, pb, pc, pd] = [a, b, c, d].map(|e| object_id(world, e).unwrap());
    let prior = world.resource::<Network>().lines[0].clone();
    let leg = world.get::<RailLeg>(source).unwrap();
    assert_eq!((leg.from, leg.to), (a, b));
    let check = |stops: &[u64], closed, from, to| ActionPlan {
        actions: vec![
            GameCommand::SetLine {
                line: 0,
                stops: stops.to_vec(),
                closed,
            },
            GameCommand::MoveTrainTo {
                train,
                line: 0,
                from,
                to,
                fraction: 1.,
            },
        ],
    };
    for blocked in [
        check(&[pd, pa, pb, pc], false, pa, pb), // physical A→B after a prepend
        check(&[pb, pd, pa], false, pb, pd),     // B→D after A→B is removed
        check(&[pd, pa, pb], true, pb, pd),      // close the loop from B back to D
    ] {
        assert!(!validate_plan(world, &blocked).accepted);
        let outcome = apply_plan(world, &blocked);
        assert!(!outcome.accepted && outcome.applied == 0, "{outcome:?}");
        assert_eq!(world.resource::<Network>().lines[0], prior);
        assert!(world.get::<PendingTransfer>(source).is_none());
    }
    let shared_track = ActionPlan {
        actions: vec![
            GameCommand::SetLine {
                line: 1,
                stops: vec![pa, pb],
                closed: false,
            },
            GameCommand::MoveTrainTo {
                train,
                line: 1,
                from: pa,
                to: pb,
                fraction: 1.,
            },
        ],
    };
    assert!(validate_plan(world, &shared_track).accepted);
    let allowed = check(&[pb, pd, pa], false, pd, pa);
    assert!(validate_plan(world, &allowed).accepted);
    assert_eq!(apply_plan(world, &allowed).applied, 2);
    assert!(
        matches!(world.get::<PendingTransfer>(source), Some(PendingTransfer::Locomotive(Some(t), _, _)) if (t.from,t.to)==(d,a))
    );
    let leg = world.get::<RailLeg>(source).unwrap();
    assert_eq!((leg.from, leg.to), (a, b));
}

#[test]
fn moving_carriage_unloads_its_six_riders_and_resizes_both_vehicles() {
    assert_carriage_transferred_at_first_stop(1);
}

#[test]
fn carriage_transfer_finishes_before_the_next_fixed_tick_can_depart() {
    assert_carriage_transferred_at_first_stop(10);
}

fn assert_carriage_transferred_at_first_stop(ticks_per_frame: u32) {
    let (mut app, ids, source, target) = fixture();
    load(&mut app, ids[0]);
    app.world_mut().write_message(VehicleCommand::MoveCarriage {
        source,
        index: 1,
        target: Some(target),
    });
    app.update();
    assert!(app.world().get::<PendingTransfer>(source).is_some());
    let tick = app.world().resource::<Time<Fixed>>().timestep();
    app.insert_resource(TimeUpdateStrategy::ManualDuration(tick * ticks_per_frame));
    finish(&mut app, source);
    assert_eq!(app.world().get::<RailLeg>(source).unwrap().from, ids[1]);
    assert_eq!(app.world().resource::<PassengerStats>().delivered, 0);
    assert_eq!(
        app.world().get::<RollingStock>(source).unwrap().carriages,
        0
    );
    assert_eq!(app.world().get::<Onboard>(source).unwrap().capacity, 6);
    assert_eq!(
        app.world().get::<Onboard>(source).unwrap().passengers.len(),
        6
    );
    assert_eq!(
        app.world().get::<RollingStock>(target).unwrap().carriages,
        1
    );
    assert_eq!(app.world().get::<Onboard>(target).unwrap().capacity, 12);
    assert_eq!(
        app.world()
            .get::<StationQueue>(ids[1])
            .unwrap()
            .passengers
            .len(),
        6
    );
    conserved(&mut app);
}
#[test]
fn paused_moving_stock_waits_until_resume_before_returning_to_inventory() {
    let (mut app, ids, source, _) = fixture();
    load(&mut app, ids[0]);
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Paused);
    run(&mut app, 2);
    app.world_mut()
        .write_message(VehicleCommand::MoveLocomotive {
            source,
            target: None,
        });
    run(&mut app, 2);
    let distance = app.world().get::<Train>(source).unwrap().distance;
    run(&mut app, 120);
    assert_eq!(app.world().get::<Train>(source).unwrap().distance, distance);
    conserved(&mut app);
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Playing);
    finish(&mut app, source);
    assert!(app.world().get::<Train>(source).is_none());
    assert_eq!(app.world().resource::<FleetUsage>().carriages_free, 1);
    conserved(&mut app);
}
#[test]
fn removing_the_destination_cancels_a_pending_move_without_losing_riders() {
    let (mut app, ids, source, _) = fixture();
    load(&mut app, ids[0]);
    app.world_mut()
        .write_message(VehicleCommand::MoveLocomotive {
            source,
            target: Some(RailPlacement {
                line: 1,
                from: ids[1],
                to: ids[3],
                distance: 40.0,
            }),
        });
    run(&mut app, 1);
    app.world_mut().resource_mut::<Network>().lines[1] = default();
    finish(&mut app, source);
    assert_eq!(app.world().get::<Train>(source).unwrap().line, 0);
    assert_eq!(
        app.world().get::<RollingStock>(source).unwrap().carriages,
        1
    );
    conserved(&mut app);
}
#[test]
fn pending_carriage_and_stock_attachments_can_exceed_four_without_overspending() {
    let (mut app, ids, source, target) = fixture();
    app.world_mut().resource_mut::<Fleet>().carriages = 5;
    for _ in 0..3 {
        app.world_mut()
            .write_message(VehicleCommand::Attach(target));
    }
    run(&mut app, 1);
    assert_eq!(
        app.world().get::<RollingStock>(target).unwrap().carriages,
        3
    );
    load(&mut app, ids[0]);
    app.world_mut().write_message(VehicleCommand::MoveCarriage {
        source,
        index: 1,
        target: Some(target),
    });
    run(&mut app, 1);
    app.world_mut().write_message(FleetCommand::Attach(1));
    app.world_mut()
        .write_message(VehicleCommand::Attach(target));
    run(&mut app, 1);
    assert_eq!(
        app.world().get::<RollingStock>(target).unwrap().carriages,
        4
    );
    finish(&mut app, source);
    assert_eq!(
        app.world().get::<RollingStock>(target).unwrap().carriages,
        5
    );
    assert_eq!(app.world().get::<Onboard>(target).unwrap().capacity, 36);
    assert_eq!(app.world().resource::<FleetUsage>().carriages_free, 0);
    conserved(&mut app);
}
#[test]
fn stock_placement_uses_the_requested_track_position_and_never_overspends() {
    let (mut app, ids, _, _) = fixture();
    let placement = RailPlacement {
        line: 1,
        from: ids[1],
        to: ids[3],
        distance: 42.0,
    };
    app.world_mut()
        .write_message(VehicleCommand::Deploy(placement));
    app.world_mut()
        .write_message(VehicleCommand::Deploy(placement));
    run(&mut app, 1);
    let world = app.world_mut();
    assert_eq!(world.query::<&Train>().iter(world).count(), 3);
    assert!(
        world
            .query::<(&Train, &RailLeg)>()
            .iter(world)
            .any(|(t, l)| t.line == 1 && t.distance == 42.0 && l.from == ids[1])
    );
    conserved(&mut app);
}
#[test]
fn invalid_stock_drops_and_duplicate_moves_preserve_inventory() {
    let (mut app, ids, source, target) = fixture();
    load(&mut app, ids[0]);
    app.world_mut()
        .write_message(VehicleCommand::Deploy(RailPlacement {
            line: 6,
            from: ids[0],
            to: ids[1],
            distance: 0.0,
        }));
    app.world_mut().write_message(VehicleCommand::MoveCarriage {
        source,
        index: 4,
        target: Some(target),
    });
    run(&mut app, 1);
    assert!(app.world().get::<PendingTransfer>(source).is_none());
    for _ in 0..2 {
        app.world_mut().write_message(VehicleCommand::MoveCarriage {
            source,
            index: 1,
            target: Some(target),
        });
    }
    run(&mut app, 1);
    finish(&mut app, source);
    assert_eq!(
        app.world().get::<RollingStock>(target).unwrap().carriages,
        1
    );
    conserved(&mut app);
}

#[test]
fn batched_fleet_commands_balance_departures_and_recall_distinct_trains() {
    let (mut app, ids, _, _) = fixture();
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Paused);
    run(&mut app, 2);
    app.world_mut().resource_mut::<Fleet>().locomotives = 4;
    app.world_mut().write_message(FleetCommand::Deploy(0));
    app.world_mut().write_message(FleetCommand::Deploy(0));
    app.update();
    let world = app.world_mut();
    let mut origins = world
        .query::<(&Train, &RailLeg)>()
        .iter(world)
        .filter(|(train, _)| train.line == 0)
        .map(|(_, leg)| leg.from)
        .collect::<Vec<_>>();
    origins.sort();
    let mut expected = vec![ids[0], ids[0], ids[1]];
    expected.sort();
    assert_eq!(
        origins, expected,
        "New trains must use the updated line load within the batch"
    );
    let world = app.world_mut();
    for (train, mut onboard) in world.query::<(&Train, &mut Onboard)>().iter_mut(world) {
        if train.line == 0 {
            onboard.passengers.extend([Passenger::new(Shape::Star); 3]);
        }
    }
    world.resource_mut::<PassengerStats>().generated = 9;
    for _ in 0..3 {
        app.world_mut().write_message(FleetCommand::Recall(0));
    }
    app.update();
    let world = app.world_mut();
    assert_eq!(world.query::<&RetiringTrain>().iter(world).count(), 3);
    world
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Playing);
    run(&mut app, 120);
    assert_eq!(count_line(&mut app, 0), 0);
    conserved(&mut app);
}

#[test]
fn reserved_stock_is_unavailable_until_released() {
    use crate::game::fleet::StockReservations;
    let (mut app, ids, _, target) = fixture();
    app.world_mut()
        .resource_mut::<StockReservations>()
        .locomotives = 1;
    app.world_mut().resource_mut::<Network>().lines[2].stops = vec![ids[0], ids[3]];
    app.world_mut().write_message(FleetCommand::Deploy(0));
    run(&mut app, 3);
    let world = app.world_mut();
    assert_eq!(world.query::<&Train>().iter(world).count(), 2);
    assert_eq!(world.resource::<FleetUsage>().locomotives_free, 0);
    *app.world_mut().resource_mut::<StockReservations>() = default();
    run(&mut app, 2);
    let world = app.world_mut();
    assert_eq!(world.query::<&Train>().iter(world).count(), 3);
    app.world_mut().resource_mut::<Fleet>().carriages = 2;
    app.world_mut()
        .resource_mut::<StockReservations>()
        .carriages = 1;
    app.world_mut().write_message(FleetCommand::Attach(1));
    app.world_mut()
        .write_message(VehicleCommand::Attach(target));
    run(&mut app, 2);
    assert_eq!(
        app.world().get::<RollingStock>(target).unwrap().carriages,
        0
    );
    *app.world_mut().resource_mut::<StockReservations>() = default();
    app.world_mut()
        .write_message(VehicleCommand::Attach(target));
    run(&mut app, 2);
    assert_eq!(
        app.world().get::<RollingStock>(target).unwrap().carriages,
        1
    );
    conserved(&mut app);
}

#[test]
fn locomotive_placed_at_an_interchange_uses_its_shorter_dwell() {
    let (mut app, ids, source, target) = fixture();
    app.world_mut()
        .insert_resource(State::new(GameState::Paused));
    app.world_mut()
        .entity_mut(ids[0])
        .insert(crate::game::interchanges::Interchange);
    app.world_mut()
        .write_message(VehicleCommand::Deploy(RailPlacement {
            line: 0,
            from: ids[0],
            to: ids[1],
            distance: 0.0,
        }));
    accept_requests(app.world_mut());
    let world = app.world_mut();
    let mut trains = world.query::<(Entity, &Train)>();
    let placed = trains
        .iter(world)
        .find(|(entity, _)| *entity != source && *entity != target)
        .unwrap();
    assert_eq!(placed.1.dwell, crate::game::interchanges::INTERCHANGE_DWELL);
    conserved(&mut app);
}

#[test]
fn extreme_rejects_every_relocation_and_recall_but_allows_unused_stock() {
    use crate::game::modes::GameMode;
    use crate::game::modes::ModeSelection;
    let (mut app, ids, source, target) = fixture();
    load(&mut app, ids[0]);
    app.world_mut().resource_mut::<ModeSelection>().active = GameMode::Extreme;
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Paused);
    run(&mut app, 2);
    let onboard = app.world().get::<Onboard>(source).unwrap().passengers.len();
    for destination in [
        None,
        Some(RailPlacement {
            line: 1,
            from: ids[1],
            to: ids[3],
            distance: 10.,
        }),
    ] {
        app.world_mut()
            .write_message(VehicleCommand::MoveLocomotive {
                source,
                target: destination,
            });
    }
    for destination in [None, Some(target)] {
        app.world_mut().write_message(VehicleCommand::MoveCarriage {
            source,
            index: 1,
            target: destination,
        });
    }
    app.world_mut().write_message(FleetCommand::Recall(0));
    run(&mut app, 3);
    assert!(app.world().get::<PendingTransfer>(source).is_none());
    assert!(app.world().get::<RetiringTrain>(source).is_none());
    assert_eq!(app.world().get::<Train>(source).unwrap().line, 0);
    assert_eq!(
        app.world().get::<RollingStock>(source).unwrap().carriages,
        1
    );
    assert_eq!(
        app.world().get::<RollingStock>(target).unwrap().carriages,
        0
    );
    assert_eq!(
        app.world().get::<Onboard>(source).unwrap().passengers.len(),
        onboard
    );
    app.world_mut().resource_mut::<Fleet>().carriages += 1;
    app.world_mut()
        .write_message(VehicleCommand::Attach(target));
    app.world_mut()
        .write_message(VehicleCommand::Deploy(RailPlacement {
            line: 0,
            from: ids[0],
            to: ids[1],
            distance: 20.,
        }));
    run(&mut app, 3);
    assert_eq!(
        app.world().get::<RollingStock>(target).unwrap().carriages,
        1
    );
    let world = app.world_mut();
    assert_eq!(world.query::<&Train>().iter(world).count(), 3);
    conserved(&mut app);
}

#[test]
fn departure_ready_platform_waiters_can_be_redistributed_or_recalled_without_losing_riders() {
    for recall in [false, true] {
        let (mut app, ids, source, _) = fixture();
        load(&mut app, ids[0]);
        app.world_mut()
            .resource_mut::<NextState<GameState>>()
            .set(GameState::Paused);
        run(&mut app, 2);
        {
            let mut train = app.world_mut().get_mut::<Train>(source).unwrap();
            train.distance = 0.;
            train.dwell = 0.;
        }
        *app.world_mut().get_mut::<TrainMotion>(source).unwrap() = TrainMotion::default();
        if recall {
            app.world_mut().write_message(FleetCommand::Recall(0));
        } else {
            app.world_mut()
                .write_message(VehicleCommand::MoveLocomotive {
                    source,
                    target: Some(RailPlacement {
                        line: 1,
                        from: ids[1],
                        to: ids[3],
                        distance: 10.,
                    }),
                });
        }
        run(&mut app, 2);
        if recall {
            app.world_mut()
                .resource_mut::<NextState<GameState>>()
                .set(GameState::Playing);
            run(&mut app, 360);
            assert!(app.world().get::<Train>(source).is_none());
        } else {
            assert_eq!(
                app.world().get::<Train>(source).unwrap().line,
                0,
                "A paused transfer must retain its riders"
            );
            app.world_mut()
                .resource_mut::<NextState<GameState>>()
                .set(GameState::Playing);
            finish(&mut app, source);
            assert_eq!(app.world().get::<Train>(source).unwrap().line, 1);
            assert!(app.world().get::<PendingTransfer>(source).is_none());
            assert!(
                app.world()
                    .get::<Onboard>(source)
                    .unwrap()
                    .passengers
                    .is_empty()
            );
        }
        conserved(&mut app);
    }
}

fn planning_with_stock(app: &mut App) {
    app.world_mut().resource_mut::<Fleet>().locomotives = 20;
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Paused);
    run(app, 2);
}
fn count_line(app: &mut App, line: usize) -> usize {
    let world = app.world_mut();
    world
        .query::<&Train>()
        .iter(world)
        .filter(|train| train.line == line)
        .count()
}
#[test]
fn batched_fleet_and_direct_placements_share_four_slots_in_every_scored_mode() {
    for mode in [
        crate::game::modes::GameMode::Normal,
        crate::game::modes::GameMode::Endless,
        crate::game::modes::GameMode::Extreme,
    ] {
        let (mut app, ids, _, _) = fixture();
        planning_with_stock(&mut app);
        app.world_mut()
            .resource_mut::<crate::game::modes::ModeSelection>()
            .active = mode;
        for _ in 0..12 {
            app.world_mut().write_message(FleetCommand::Deploy(0));
        }
        for _ in 0..2 {
            app.world_mut().write_message(FleetCommand::Deploy(1));
        }
        for _ in 0..12 {
            app.world_mut()
                .write_message(VehicleCommand::Deploy(RailPlacement {
                    line: 1,
                    from: ids[1],
                    to: ids[3],
                    distance: 50.,
                }));
        }
        run(&mut app, 2);
        assert_eq!(count_line(&mut app, 0), 4);
        assert_eq!(count_line(&mut app, 1), 4);
        assert_eq!(app.world().resource::<FleetUsage>().locomotives_free, 12);
        assert_eq!(
            app.world().resource::<FleetUsage>().line_load.0[..2],
            [4, 4]
        );
        conserved(&mut app);
    }
}
#[test]
fn loaded_transfer_reserves_the_last_slot_against_both_deployment_apis() {
    let (mut app, ids, source, _) = fixture();
    load(&mut app, ids[0]);
    planning_with_stock(&mut app);
    for _ in 0..2 {
        app.world_mut().write_message(FleetCommand::Deploy(1));
    }
    run(&mut app, 2);
    let target = RailPlacement {
        line: 1,
        from: ids[1],
        to: ids[3],
        distance: 80.,
    };
    let riders = app.world().get::<Onboard>(source).unwrap().clone();
    app.world_mut()
        .write_message(VehicleCommand::MoveLocomotive {
            source,
            target: Some(target),
        });
    app.world_mut()
        .write_message(VehicleCommand::Deploy(target));
    run(&mut app, 2);
    assert!(app.world().get::<PendingTransfer>(source).is_some());
    assert_eq!(app.world().get::<Onboard>(source).unwrap(), &riders);
    assert_eq!(count_line(&mut app, 1), 3);
    assert_eq!(app.world().resource::<FleetUsage>().line_load.0[1], 4);
    app.world_mut().write_message(FleetCommand::Deploy(1));
    run(&mut app, 2);
    assert_eq!(count_line(&mut app, 1), 3);
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Playing);
    run(&mut app, 2);
    finish(&mut app, source);
    assert_eq!(app.world().get::<Train>(source).unwrap().line, 1);
    assert_eq!(count_line(&mut app, 1), 4);
    assert_eq!(app.world().resource::<FleetUsage>().line_load.0[1], 4);
    assert!(
        app.world()
            .get::<Onboard>(source)
            .unwrap()
            .passengers
            .is_empty()
    );
    conserved(&mut app);
}
#[test]
fn a_full_line_still_allows_its_own_train_to_move_to_an_eligible_segment() {
    let (mut app, ids, source, _) = fixture();
    load(&mut app, ids[0]);
    planning_with_stock(&mut app);
    for _ in 0..3 {
        app.world_mut().write_message(FleetCommand::Deploy(1));
    }
    for _ in 0..3 {
        app.world_mut().write_message(FleetCommand::Deploy(0));
    }
    run(&mut app, 2);
    let riders = app.world().get::<Onboard>(source).unwrap().clone();
    let old_path = app
        .world()
        .get::<RailLeg>(source)
        .unwrap()
        .path
        .points()
        .to_vec();
    app.world_mut()
        .write_message(VehicleCommand::MoveLocomotive {
            source,
            target: Some(RailPlacement {
                line: 1,
                from: ids[1],
                to: ids[3],
                distance: 50.,
            }),
        });
    run(&mut app, 2);
    assert!(app.world().get::<PendingTransfer>(source).is_none());
    assert_eq!(app.world().get::<Onboard>(source).unwrap(), &riders);
    assert_eq!(
        app.world().get::<RailLeg>(source).unwrap().path.points(),
        old_path
    );
    assert_eq!(app.world().get::<Train>(source).unwrap().line, 0);
    app.world_mut()
        .write_message(VehicleCommand::MoveLocomotive {
            source,
            target: Some(RailPlacement {
                line: 0,
                from: ids[2],
                to: ids[1],
                distance: 60.,
            }),
        });
    run(&mut app, 2);
    assert!(app.world().get::<PendingTransfer>(source).is_some());
    assert_eq!(app.world().resource::<FleetUsage>().line_load.0[0], 4);
    assert_eq!(count_line(&mut app, 0), 4);
    conserved(&mut app);
}
#[test]
fn competing_incoming_locomotives_cannot_reserve_the_same_last_slot() {
    let (mut app, ids, source, _) = fixture();
    planning_with_stock(&mut app);
    app.world_mut().resource_mut::<Network>().lines[2].stops = vec![ids[0], ids[3]];
    for _ in 0..2 {
        app.world_mut().write_message(FleetCommand::Deploy(1));
    }
    app.world_mut().write_message(FleetCommand::Deploy(2));
    run(&mut app, 2);
    let world = app.world_mut();
    let second = world
        .query::<(Entity, &Train)>()
        .iter(world)
        .find(|(_, train)| train.line == 2)
        .unwrap()
        .0;
    for entity in [source, second] {
        let mut train = world.get_mut::<Train>(entity).unwrap();
        train.distance = 50.;
        train.dwell = 0.;
    }
    let target = Some(RailPlacement {
        line: 1,
        from: ids[1],
        to: ids[3],
        distance: 80.,
    });
    for source in [source, second] {
        world.write_message(VehicleCommand::MoveLocomotive { source, target });
    }
    run(&mut app, 2);
    assert!(app.world().get::<PendingTransfer>(source).is_some());
    assert!(app.world().get::<PendingTransfer>(second).is_none());
    assert_eq!(app.world().resource::<FleetUsage>().line_load.0[1], 4);
    conserved(&mut app);
}
#[test]
fn automatic_first_service_respects_incoming_reservations_and_reuses_cancelled_slots() {
    let (mut app, ids, _, old_target) = fixture();
    planning_with_stock(&mut app);
    app.world_mut().despawn(old_target);
    for _ in 0..3 {
        app.world_mut().write_message(FleetCommand::Deploy(0));
    }
    run(&mut app, 2);
    let world = app.world_mut();
    let sources = world
        .query_filtered::<Entity, With<Train>>()
        .iter(world)
        .collect::<Vec<_>>();
    assert_eq!(sources.len(), 4);
    for source in &sources {
        let mut train = world.get_mut::<Train>(*source).unwrap();
        train.distance = 50.;
        train.dwell = 0.;
        world.write_message(VehicleCommand::MoveLocomotive {
            source: *source,
            target: Some(RailPlacement {
                line: 1,
                from: ids[1],
                to: ids[3],
                distance: 80.,
            }),
        });
    }
    world.resource_mut::<Fleet>().serviced.remove(&1);
    run(&mut app, 2);
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Playing);
    run(&mut app, 5);
    assert_eq!(count_line(&mut app, 1), 0);
    assert_eq!(app.world().resource::<FleetUsage>().line_load.0[1], 4);
    app.world_mut()
        .entity_mut(sources[0])
        .remove::<PendingTransfer>();
    run(&mut app, 2);
    assert_eq!(count_line(&mut app, 1), 1);
    assert_eq!(app.world().resource::<FleetUsage>().line_load.0[1], 4);
    conserved(&mut app);
}

#[test]
fn reverse_placements_deliver_in_the_actual_direction_on_open_lines_and_circuits() {
    for closed in [false, true] {
        let (mut app, ids, source, target) = fixture();
        if closed {
            app.world_mut().get_mut::<Station>(ids[2]).unwrap().position = Vec2::new(260., 130.);
        }
        app.world_mut().resource_mut::<Network>().lines[0].closed = closed;
        let placement = RailPlacement {
            line: 0,
            from: if closed { ids[0] } else { ids[1] },
            to: if closed { ids[2] } else { ids[0] },
            distance: 30.,
        };
        assert!(placement.valid(app.world().resource::<Network>()));
        assert_eq!(
            placement.direction(app.world().resource::<Network>()),
            Some(-1)
        );
        app.world_mut()
            .write_message(VehicleCommand::Deploy(placement));
        run(&mut app, 2);
        let world = app.world_mut();
        let entity = world
            .query::<(Entity, &Train)>()
            .iter(world)
            .find(|(entity, _)| *entity != source && *entity != target)
            .unwrap()
            .0;
        assert_eq!(world.get::<Train>(entity).unwrap().direction, -1);
        assert_eq!(world.get::<RailLeg>(entity).unwrap().from, placement.from);
        world.get_mut::<Onboard>(entity).unwrap().passengers =
            vec![Passenger::new(if closed { Shape::Square } else { Shape::Circle }); 2];
        world.resource_mut::<PassengerStats>().generated = 2;
        run(&mut app, 600);
        assert_eq!(app.world().resource::<PassengerStats>().delivered, 2);
        conserved(&mut app);
    }
}

#[test]
fn loaded_redistribution_preserves_the_requested_reverse_direction_after_unloading() {
    let (mut app, ids, source, _) = fixture();
    load(&mut app, ids[0]);
    app.world_mut()
        .write_message(VehicleCommand::MoveLocomotive {
            source,
            target: Some(RailPlacement {
                line: 1,
                from: ids[3],
                to: ids[1],
                distance: 40.,
            }),
        });
    run(&mut app, 1);
    assert!(app.world().get::<PendingTransfer>(source).is_some());
    finish(&mut app, source);
    assert_eq!(app.world().get::<Train>(source).unwrap().direction, -1);
    assert_eq!(app.world().get::<RailLeg>(source).unwrap().from, ids[3]);
    assert_eq!(app.world().get::<RailLeg>(source).unwrap().to, ids[1]);
    assert_eq!(
        app.world().get::<RollingStock>(source).unwrap().carriages,
        1
    );
    assert!(
        app.world()
            .get::<Onboard>(source)
            .unwrap()
            .passengers
            .is_empty()
    );
    conserved(&mut app);
}

#[test]
fn redeployment_unloading_preserves_trip_distance_and_records_each_arrival_once() {
    let (mut app, ids, source, _) = fixture();
    let mut arrived = Passenger::new(Shape::Circle);
    arrived.distance = 42.;
    arrived.waiting = 3.;
    arrived.transfers = 2;
    let mut transferring = Passenger::new(Shape::Square);
    transferring.distance = 30.;
    transferring.waiting = 5.;
    transferring.transfers = 1;
    transferring.last_train = Some(source);
    app.world_mut()
        .get_mut::<Onboard>(source)
        .unwrap()
        .passengers = vec![arrived, transferring];
    app.world_mut().resource_mut::<PassengerStats>().generated = 2;
    unload(app.world_mut(), source, ids[0], None);
    assert_eq!(app.world().resource::<PassengerStats>().delivered, 1);
    assert_eq!(
        app.world().resource::<PassengerStats>().delivered_distance,
        42.
    );
    assert_eq!(
        app.world().resource::<PassengerStats>().delivered_waiting,
        3.
    );
    assert_eq!(
        app.world().resource::<PassengerStats>().delivered_transfers,
        2
    );
    assert_eq!(
        app.world()
            .get::<StationQueue>(ids[0])
            .unwrap()
            .passengers
            .front()
            .unwrap()
            .distance,
        30.
    );
    unload(app.world_mut(), source, ids[0], None);
    assert_eq!(
        app.world().resource::<PassengerStats>().delivered_distance,
        42.
    );
    assert_eq!(
        app.world().resource::<PassengerStats>().delivered_waiting,
        3.
    );
    assert_eq!(
        app.world().resource::<PassengerStats>().delivered_transfers,
        2
    );
    assert!(
        app.world()
            .get::<Onboard>(source)
            .unwrap()
            .passengers
            .is_empty()
    );
    app.world_mut().get_mut::<Train>(source).unwrap().dwell = 0.5;
    run(&mut app, 30);
    let passenger = app
        .world()
        .get::<Onboard>(source)
        .unwrap()
        .passengers
        .first()
        .unwrap();
    assert_eq!(
        passenger.transfers, 1,
        "Reboarding the same locomotive counted as a transfer"
    );
    assert_eq!(passenger.distance, 30.);
    assert!(passenger.waiting > 5.);
}

#[test]
fn neither_atomic_commands_nor_desktop_drags_can_reassign_a_closed_lines_train() {
    use crate::game::commands::{
        ActionPlan, GameCommand, ObjectId, apply_plan, public_action_mask, sync_object_ids,
        validate_plan,
    };
    let (mut app, [a, b, c, d], source, _) = fixture();
    let world = app.world_mut();
    sync_object_ids(world);
    let [pa, pb, pc, pd] = [a, b, c, d].map(|e| world.get::<ObjectId>(e).unwrap().0);
    let id = world.get::<ObjectId>(source).unwrap().0;
    let redraw = |stops| GameCommand::SetLine {
        line: 0,
        stops,
        closed: false,
    };
    assert!(
        apply_plan(
            world,
            &ActionPlan {
                actions: vec![redraw(vec![pa, pb])]
            }
        )
        .accepted
    );
    let disjoint = redraw(vec![pc, pd]);
    let plan = ActionPlan {
        actions: vec![
            disjoint.clone(),
            GameCommand::MoveTrainTo {
                train: id,
                line: 0,
                from: pc,
                to: pd,
                fraction: 0.,
            },
        ],
    };
    assert!(!validate_plan(world, &plan).accepted);
    assert!(!apply_plan(world, &plan).accepted);
    assert_eq!(world.resource::<Network>().lines[0].stops, [a, b]);
    assert!(
        apply_plan(
            world,
            &ActionPlan {
                actions: vec![disjoint]
            }
        )
        .accepted
    );
    let mask = public_action_mask(world);
    assert!(mask.move_train.iter().all(|m| m.train != id));
    assert!(!mask.recall_train.contains(&0));
    assert!(!mask.attach_carriage.contains(&0));
    world.write_message(VehicleCommand::MoveLocomotive {
        source,
        target: Some(RailPlacement {
            line: 0,
            from: c,
            to: d,
            distance: 0.,
        }),
    });
    accept_requests(world);
    assert!(world.get::<PendingTransfer>(source).is_none());
}

#[test]
fn an_order_for_a_withdrawn_link_cannot_land_on_a_later_copy_of_it() {
    let (mut app, [a, b, c, d], source, _) = fixture();
    let world = app.world_mut();
    world.write_message(VehicleCommand::MoveLocomotive {
        source,
        target: Some(RailPlacement {
            line: 1,
            from: b,
            to: d,
            distance: 0.,
        }),
    });
    accept_requests(world);
    assert!(world.get::<PendingTransfer>(source).is_some());
    let mut network = world.resource_mut::<Network>();
    for stops in [[a, c], [b, d]] {
        assert!(network.replace_line(
            1,
            crate::game::network::Line {
                stops: stops.to_vec(),
                closed: false
            },
            crate::game::modes::GameMode::Normal
        ));
    }
    run(&mut app, 3);
    assert_eq!(app.world().get::<Train>(source).unwrap().line, 0);
    assert!(app.world().get::<PendingTransfer>(source).is_none());
}

#[test]
fn a_recreated_partial_link_is_a_different_drop_target_from_the_one_under_the_train() {
    let (mut app, [a, b, c, d], source, _) = fixture();
    let world = app.world_mut();
    let leg = world.get::<RailLeg>(source).unwrap();
    assert_eq!((leg.from, leg.to), (a, b));
    let mut network = world.resource_mut::<Network>();
    for stops in [vec![a, d, b, c], vec![a, b, c]] {
        assert!(network.replace_line(
            0,
            crate::game::network::Line {
                stops,
                closed: false
            },
            crate::game::modes::GameMode::Normal
        ));
    }
    world.write_message(VehicleCommand::MoveLocomotive {
        source,
        target: Some(RailPlacement {
            line: 0,
            from: a,
            to: b,
            distance: 0.,
        }),
    });
    accept_requests(world);
    assert!(
        world.get::<PendingTransfer>(source).is_some(),
        "same stations on a newly drawn link must accept the drop"
    );
}

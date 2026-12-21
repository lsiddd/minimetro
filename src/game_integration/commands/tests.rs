use super::*;
use bevy::time::TimeUpdateStrategy;
use std::time::Duration;

fn fixture() -> (App, Vec<u64>) {
    let mut app = crate::build_seeded_headless_app(42);
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO));
    app.update();
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Paused);
    app.update();
    app.insert_resource(Terrain::default());
    sync_object_ids(app.world_mut());
    let mut ids = app
        .world_mut()
        .query::<(&Station, &ObjectId)>()
        .iter(app.world())
        .map(|(_, id)| id.0)
        .collect::<Vec<_>>();
    ids.sort_unstable();
    assert!(ids.len() >= 3);
    (app, ids)
}

fn route(line: usize, stops: &[u64]) -> GameCommand {
    GameCommand::SetLine {
        line,
        stops: stops.to_vec(),
        closed: false,
    }
}

#[test]
fn directed_deployment_matches_a_reversed_pointer_drop_on_a_curved_closing_segment() {
    for directed_fraction in [0.75, 1.] {
        assert_reversed_pointer_drop(directed_fraction);
    }
}

fn assert_reversed_pointer_drop(directed_fraction: f32) {
    use crate::game::transfers::{RailPlacement, VehicleCommand};
    let (mut app, ids) = fixture();
    let entities = ids[..3]
        .iter()
        .map(|id| entity_for(app.world_mut(), *id).unwrap())
        .collect::<Vec<_>>();
    for (&entity, position) in entities.iter().zip([
        Vec2::new(-180., -100.),
        Vec2::new(15., 120.),
        Vec2::new(175., -27.),
    ]) {
        app.world_mut().get_mut::<Station>(entity).unwrap().position = position;
    }
    let outcome = apply_plan(
        app.world_mut(),
        &ActionPlan {
            actions: vec![
                GameCommand::SetLine {
                    line: 0,
                    stops: ids[..3].to_vec(),
                    closed: true,
                },
                GameCommand::DeployTrainAt {
                    line: 0,
                    from: ids[0],
                    to: ids[2],
                    fraction: directed_fraction,
                },
            ],
        },
    );
    assert!(outcome.accepted, "{outcome:?}");
    let world = app.world_mut();
    let agent = world
        .query_filtered::<Entity, With<Train>>()
        .single(world)
        .unwrap();
    let (from, to) = (entities[2], entities[0]);
    let forward_path =
        crate::game::tracks::path_for(world.resource::<Network>(), 0, from, to, |id| {
            world.get::<Station>(id).map(|s| s.position)
        })
        .unwrap();
    assert!(forward_path.points().len() > 3);
    let cursor = forward_path
        .sample(forward_path.length() * (1. - directed_fraction))
        .0;
    let (distance, _) = forward_path.project(cursor);
    // Shift in vehicle_input::rail reverses the canonical traversal.
    world.write_message(VehicleCommand::Deploy(RailPlacement {
        line: 0,
        from: to,
        to: from,
        distance: forward_path.length() - distance,
    }));
    crate::game::testing::accept_requests(world);
    let manual = world
        .query_filtered::<Entity, With<Train>>()
        .iter(world)
        .find(|id| *id != agent)
        .unwrap();
    for id in [agent, manual] {
        let train = world.get::<Train>(id).unwrap();
        let leg = world.get::<RailLeg>(id).unwrap();
        assert_eq!((leg.from, leg.to, train.direction), (to, from, -1));
        assert_eq!(train.dwell, 0.);
        assert!(
            world
                .get::<Transform>(id)
                .unwrap()
                .translation
                .truncate()
                .distance(cursor)
                < 0.001
        );
    }
    assert!(
        (world.get::<Train>(agent).unwrap().distance
            - world.get::<Train>(manual).unwrap().distance)
            .abs()
            < 0.001
    );
}

#[test]
fn invalid_public_rail_targets_leave_a_staged_route_and_stock_untouched() {
    let (mut app, ids) = fixture();
    for (from, to, fraction) in [
        (ids[0], ids[0], 0.5),
        (ids[0], ids[2], 0.5),
        (ids[0], u64::MAX, 0.5),
        (ids[0], ids[1], f32::NAN),
        (ids[0], ids[1], -0.1),
        (ids[0], ids[1], 1.1),
    ] {
        let plan = ActionPlan {
            actions: vec![
                route(0, &ids[..3]),
                GameCommand::DeployTrainAt {
                    line: 0,
                    from,
                    to,
                    fraction,
                },
            ],
        };
        assert!(!validate_plan(app.world_mut(), &plan).accepted);
        assert!(!apply_plan(app.world_mut(), &plan).accepted);
        assert!(app.world().resource::<Network>().lines[0].stops.is_empty());
        assert_eq!(
            app.world_mut().query::<&Train>().iter(app.world()).count(),
            0
        );
    }
}

#[test]
fn invalid_later_action_leaves_all_game_edits_unpublished() {
    let (mut app, ids) = fixture();
    let before = app.world().resource::<Network>().lines.clone();
    let outcome = apply_plan(
        app.world_mut(),
        &ActionPlan {
            actions: vec![
                route(0, &ids[..2]),
                GameCommand::InstallInterchange { station: u64::MAX },
            ],
        },
    );
    assert!(!outcome.accepted);
    assert_eq!(outcome.applied, 0);
    assert_eq!(app.world().resource::<Network>().lines, before);
    assert_eq!(
        app.world_mut().query::<&Train>().iter(app.world()).count(),
        0
    );
}

#[test]
fn sequential_plan_builds_deploys_and_attaches_without_advancing_time() {
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<Fleet>().carriages = 10;
    let before = app
        .world()
        .resource::<crate::game::state::GameClock>()
        .elapsed;
    let mut actions = vec![route(0, &ids[..2]), GameCommand::DeployTrain { line: 0 }];
    actions.extend(std::iter::repeat_n(
        GameCommand::AttachCarriage { line: 0 },
        10,
    ));
    for actions in actions.chunks(3) {
        let outcome = apply_plan(
            app.world_mut(),
            &ActionPlan {
                actions: actions.to_vec(),
            },
        );
        assert!(outcome.accepted, "{outcome:?}");
        assert_eq!(outcome.applied, actions.len());
    }
    let (_, stock, onboard, id) = app
        .world_mut()
        .query::<(&Train, &RollingStock, &Onboard, &ObjectId)>()
        .single(app.world())
        .unwrap();
    assert_eq!(stock.carriages, 10);
    assert_eq!(onboard.capacity, 11 * TRAIN_CAPACITY);
    assert!(!ids.contains(&id.0));
    assert_eq!(
        app.world()
            .resource::<crate::game::state::GameClock>()
            .elapsed,
        before
    );
}

#[test]
fn planned_deployments_reserve_stock_before_any_spawn() {
    let (mut app, ids) = fixture();
    assert!(
        apply_plan(
            app.world_mut(),
            &ActionPlan {
                actions: vec![route(0, &ids[..2])]
            }
        )
        .accepted
    );
    app.world_mut().resource_mut::<Fleet>().locomotives = 1;
    let outcome = apply_plan(
        app.world_mut(),
        &ActionPlan {
            actions: vec![
                GameCommand::DeployTrain { line: 0 },
                GameCommand::DeployTrain { line: 0 },
            ],
        },
    );
    assert!(!outcome.accepted);
    assert_eq!(
        app.world_mut().query::<&Train>().iter(app.world()).count(),
        0
    );
}

#[test]
fn repeated_interchange_is_rejected_atomically() {
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<InterchangeStock>().total = 2;
    let entity = entity_for(app.world_mut(), ids[0]).unwrap();
    let capacity = app.world().get::<StationQueue>(entity).unwrap().capacity;
    let outcome = apply_plan(
        app.world_mut(),
        &ActionPlan {
            actions: vec![
                GameCommand::InstallInterchange { station: ids[0] },
                GameCommand::InstallInterchange { station: ids[0] },
            ],
        },
    );
    assert!(!outcome.accepted);
    assert!(app.world().get::<Interchange>(entity).is_none());
    assert_eq!(
        app.world().get::<StationQueue>(entity).unwrap().capacity,
        capacity
    );
}

#[test]
fn occupied_old_rails_reserve_the_same_tunnels_for_humans_and_agents() {
    let (mut app, ids) = fixture();
    let entities = ids
        .iter()
        .take(3)
        .map(|id| entity_for(app.world_mut(), *id).unwrap())
        .collect::<Vec<_>>();
    for (entity, point) in entities.iter().zip([
        Vec2::new(-200., -120.),
        Vec2::new(-200., 120.),
        Vec2::new(200., 120.),
    ]) {
        app.world_mut()
            .get_mut::<Station>(*entity)
            .unwrap()
            .position = point;
    }
    app.insert_resource(Terrain {
        river: Some(crate::game::terrain::River {
            centers: vec![Vec2::new(-1000., 0.), Vec2::new(1000., 0.)],
            ribbon: Vec::new(),
            half_width: 10.,
            widths: Vec::new(),
            islands: Vec::new(),
        }),
    });
    app.world_mut().resource_mut::<TunnelBudget>().total = 1;
    assert!(
        apply_plan(
            app.world_mut(),
            &ActionPlan {
                actions: vec![route(0, &ids[..2]), GameCommand::DeployTrain { line: 0 },]
            }
        )
        .accepted
    );
    let route = Line {
        stops: vec![entities[0], entities[2]],
        closed: false,
    };
    let mut system = bevy::ecs::system::SystemState::<crate::game::terrain::RouteEnvironment>::new(
        app.world_mut(),
    );
    let environment = system.get(app.world()).unwrap();
    let human = environment.validate(app.world().resource::<Network>(), 0, &route);
    assert!(human.is_err());
    let outcome = apply_plan(
        app.world_mut(),
        &ActionPlan {
            actions: vec![GameCommand::SetLine {
                line: 0,
                stops: vec![ids[0], ids[2]],
                closed: false,
            }],
        },
    );
    assert!(!outcome.accepted);
    assert!(outcome.reason.unwrap().contains("2 tunnels"));
}

#[test]
fn masks_honor_pending_transfers_and_extreme_mode() {
    let (mut app, ids) = fixture();
    assert!(
        apply_plan(
            app.world_mut(),
            &ActionPlan {
                actions: vec![
                    route(0, &ids[..2]),
                    route(1, &ids[1..3]),
                    GameCommand::DeployTrain { line: 0 },
                ]
            }
        )
        .accepted
    );
    let id = app
        .world_mut()
        .query::<(&Train, &ObjectId)>()
        .single(app.world())
        .unwrap()
        .1
        .0;
    assert!(
        public_action_mask(app.world_mut())
            .move_train
            .iter()
            .any(|m| m.train == id)
    );
    assert!(
        apply_plan(
            app.world_mut(),
            &ActionPlan {
                actions: vec![GameCommand::MoveTrain { train: id, line: 1 },]
            }
        )
        .accepted
    );
    let mask = public_action_mask(app.world_mut());
    assert!(mask.recall_train.is_empty());
    assert!(!mask.move_train.iter().any(|m| m.train == id));
    app.world_mut().resource_mut::<ModeSelection>().active = GameMode::Extreme;
    assert!(public_action_mask(app.world_mut()).move_train.is_empty());
}

#[test]
fn object_ids_survive_entity_remapping_without_using_entity_bits() {
    let (mut app, ids) = fixture();
    let old = entity_for(app.world_mut(), ids[0]).unwrap();
    let station = app.world().get::<Station>(old).unwrap().clone();
    app.world_mut().despawn(old);
    let new = app.world_mut().spawn((station, ObjectId(ids[0]))).id();
    sync_object_ids(app.world_mut());
    assert_ne!(old, new);
    assert_eq!(entity_for(app.world_mut(), ids[0]), Some(new));
    assert_eq!(object_id(app.world(), new), Some(ids[0]));
}

#[test]
fn overlong_plans_and_repeated_stations_are_explicitly_rejected() {
    let (mut app, ids) = fixture();
    assert!(
        !apply_plan(
            app.world_mut(),
            &ActionPlan {
                actions: vec![GameCommand::Wait; 4]
            }
        )
        .accepted
    );
    assert!(
        !apply_plan(
            app.world_mut(),
            &ActionPlan {
                actions: vec![route(0, &[ids[0], ids[0]])]
            }
        )
        .accepted
    );
    assert!(app.world().resource::<Network>().lines[0].stops.is_empty());
}

#[test]
fn upgrade_grants_are_rolled_back_if_a_later_action_fails() {
    let (mut app, ids) = fixture();
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Upgrade);
    app.world_mut().resource_mut::<WeeklyProgress>().offers = Some([
        crate::game::progression::Upgrade::Carriage,
        crate::game::progression::Upgrade::Tunnels,
    ]);
    let before = app.world().resource::<Fleet>().carriages;
    assert_eq!(
        public_action_mask(app.world_mut()).choose_upgrade,
        vec![0, 1]
    );
    let outcome = apply_plan(
        app.world_mut(),
        &ActionPlan {
            actions: vec![
                GameCommand::ChooseUpgrade { index: 0 },
                route(0, &[ids[0], u64::MAX]),
            ],
        },
    );
    assert!(!outcome.accepted);
    assert_eq!(app.world().resource::<Fleet>().carriages, before);
    assert!(app.world().resource::<WeeklyProgress>().offers.is_some());
    assert!(
        apply_plan(
            app.world_mut(),
            &ActionPlan {
                actions: vec![GameCommand::ChooseUpgrade { index: 0 },]
            }
        )
        .accepted
    );
    assert_eq!(app.world().resource::<Fleet>().carriages, before + 1);
    assert!(app.world().resource::<WeeklyProgress>().offers.is_none());
}

#[test]
fn direct_and_existing_fleet_commands_create_equivalent_trains() {
    let (mut direct, direct_ids) = fixture();
    let (mut manual, manual_ids) = fixture();
    for (app, ids) in [(&mut direct, direct_ids), (&mut manual, manual_ids)] {
        assert!(
            apply_plan(
                app.world_mut(),
                &ActionPlan {
                    actions: vec![route(0, &ids[..2])]
                }
            )
            .accepted
        );
        app.world_mut().resource_mut::<Fleet>().carriages = 1;
    }
    assert!(
        apply_plan(
            direct.world_mut(),
            &ActionPlan {
                actions: vec![GameCommand::DeployTrain { line: 0 }]
            }
        )
        .accepted
    );
    manual
        .world_mut()
        .write_message(crate::game::fleet::FleetCommand::Deploy(0));
    manual.update();
    assert!(
        apply_plan(
            direct.world_mut(),
            &ActionPlan {
                actions: vec![GameCommand::AttachCarriage { line: 0 }]
            }
        )
        .accepted
    );
    manual
        .world_mut()
        .write_message(crate::game::fleet::FleetCommand::Attach(0));
    manual.update();
    let state = |app: &mut App| {
        let (train, leg, stock, onboard) = app
            .world_mut()
            .query::<(&Train, &RailLeg, &RollingStock, &Onboard)>()
            .single(app.world())
            .unwrap();
        (
            train.line,
            train.distance,
            train.direction,
            train.dwell,
            leg.path.length(),
            stock.carriages,
            onboard.capacity,
            onboard.passengers.clone(),
        )
    };
    assert_eq!(state(&mut direct), state(&mut manual));
}

#[test]
fn line_limits_include_pending_incoming_reservations() {
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<Fleet>().locomotives = 6;
    assert!(
        apply_plan(
            app.world_mut(),
            &ActionPlan {
                actions: vec![
                    route(0, &ids[..2]),
                    route(1, &ids[1..3]),
                    GameCommand::DeployTrain { line: 0 },
                ]
            }
        )
        .accepted
    );
    assert!(
        apply_plan(
            app.world_mut(),
            &ActionPlan {
                actions: vec![
                    GameCommand::DeployTrain { line: 0 },
                    GameCommand::DeployTrain { line: 0 },
                    GameCommand::DeployTrain { line: 1 },
                ]
            }
        )
        .accepted
    );
    let incoming = app
        .world_mut()
        .query::<(&Train, &ObjectId)>()
        .iter(app.world())
        .find(|(train, _)| train.line == 1)
        .unwrap()
        .1
        .0;
    assert!(
        apply_plan(
            app.world_mut(),
            &ActionPlan {
                actions: vec![GameCommand::MoveTrain {
                    train: incoming,
                    line: 0
                },]
            }
        )
        .accepted
    );
    assert!(
        !public_action_mask(app.world_mut())
            .deploy_train
            .contains(&0)
    );
    assert!(
        !apply_plan(
            app.world_mut(),
            &ActionPlan {
                actions: vec![GameCommand::DeployTrain { line: 0 },]
            }
        )
        .accepted
    );
}

#[test]
fn a_fifth_shared_connection_is_rejected_in_both_directions() {
    let [a, b] = [1, 2].map(Entity::from_bits);
    let mut network = Network::default();
    network.unlocked = 7;
    let route = Line {
        stops: vec![a, b],
        closed: false,
    };
    for i in 0..4 {
        assert!(network.replace_line(i, route.clone(), GameMode::Normal));
    }
    assert!(!network.replace_line(4, route, GameMode::Normal));
    assert!(!network.replace_line(
        4,
        Line {
            stops: vec![b, a],
            closed: false
        },
        GameMode::Normal
    ));
    assert!(network.replace_line(0, Line::default(), GameMode::Normal));
    assert!(network.replace_line(
        4,
        Line {
            stops: vec![b, a],
            closed: false
        },
        GameMode::Normal
    ));
}

#[test]
fn a_self_crossing_route_is_rejected_but_a_simple_loop_is_allowed() {
    let [a, b, c, d] = [1, 2, 3, 4].map(Entity::from_bits);
    let positions = HashMap::from([
        (a, Vec2::new(-200., -200.)),
        (b, Vec2::new(200., 200.)),
        (c, Vec2::new(-200., 200.)),
        (d, Vec2::new(200., -200.)),
    ]);
    let network = Network::default();
    let terrain = Terrain::default();
    let budget = TunnelBudget::default();
    let crossed = Line {
        stops: vec![a, b, c, d],
        closed: false,
    };
    assert!(
        validate_tunnel_budget(&network, 0, &crossed, &terrain, &budget, &positions, &[]).is_err()
    );
    let simple = Line {
        stops: vec![a, c, b, d],
        closed: true,
    };
    assert!(
        validate_tunnel_budget(&network, 0, &simple, &terrain, &budget, &positions, &[]).is_ok()
    );
}

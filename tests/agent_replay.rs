use bevy::prelude::*;
use mini_metro::{
    application::agent::{Simulator, observe_world},
    game::{
        commands::{ActionPlan, GameCommand},
        maps::CityMap,
        modes::GameMode,
        state::GameState,
    },
    platform::agent::{ReplayData, ReplayPlugin},
};
use std::collections::VecDeque;

#[test]
fn recorded_commands_reproduce_the_accelerated_collectors_visible_state() {
    for city in CityMap::ALL {
        compare_replay(city);
    }
}

fn compare_replay(city: CityMap) {
    let mut simulator = Simulator::with_map_mode(42, city, GameMode::Normal);
    let stops = simulator
        .observe()
        .stations
        .iter()
        .map(|station| station.id)
        .collect::<Vec<_>>();
    let mut first = ActionPlan {
        actions: vec![GameCommand::SetLine {
            line: 0,
            stops: stops[..2].to_vec(),
            closed: false,
        }],
    };
    if city == CityMap::London {
        first.actions.push(GameCommand::DeployTrainAt {
            line: 0,
            from: stops[1],
            to: stops[0],
            fraction: 0.4,
        });
    }
    // Some cities have too little stock for this route. Replaying a refused
    // decision must leave the same state as the accelerated collector, too.
    let first_outcome = simulator.apply_plan(&first);
    simulator.advance_ticks(120);
    let mut second = ActionPlan {
        actions: vec![GameCommand::SetLine {
            line: 0,
            stops: stops.clone(),
            closed: false,
        }],
    };
    if city == CityMap::London {
        second.actions.push(GameCommand::MoveTrainTo {
            train: simulator.observe().trains[0].id,
            line: 0,
            from: stops[2],
            to: stops[1],
            fraction: 0.0,
        });
    }
    let second_outcome = simulator.apply_plan(&second);
    if city == CityMap::London {
        assert!(first_outcome.accepted && second_outcome.accepted);
    }
    simulator.advance_ticks(240);
    let expected = simulator.observe();
    let replay = ReplayData {
        seed: 42,
        city,
        decisions: VecDeque::from([(0, first), (120, second)]),
        final_tick: Some(360),
        expected_score: Some(expected.score),
    };
    let mut app = mini_metro::build_headless_app();
    app.add_plugins(ReplayPlugin(replay));
    for _ in 0..400 {
        app.update();
        if *app.world().resource::<State<GameState>>().get() == GameState::Paused {
            break;
        }
    }
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Paused
    );
    assert_eq!(expected.map, city);
    assert_eq!(observe_world(app.world_mut(), 360), expected, "{city:?}");
}

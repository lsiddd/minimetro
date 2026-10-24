use bevy::prelude::*;
use mini_metro::{
    application::agent::{Simulator, observe_world},
    game::{
        commands::{ActionPlan, GameCommand},
        state::GameState,
    },
    platform::agent::{ReplayData, ReplayPlugin},
};
use std::collections::VecDeque;

#[test]
fn recorded_commands_reproduce_the_accelerated_collectors_visible_state() {
    let mut simulator = Simulator::new(42);
    let stops = simulator
        .observe()
        .stations
        .iter()
        .map(|station| station.id)
        .collect::<Vec<_>>();
    let first = ActionPlan {
        actions: vec![GameCommand::SetLine {
            line: 0,
            stops: stops[..2].to_vec(),
            closed: false,
        }],
    };
    let second = ActionPlan {
        actions: vec![GameCommand::SetLine {
            line: 0,
            stops,
            closed: false,
        }],
    };
    assert!(simulator.apply_plan(&first).accepted);
    simulator.advance_ticks(120);
    assert!(simulator.apply_plan(&second).accepted);
    simulator.advance_ticks(240);
    let expected = simulator.observe();
    let replay = ReplayData {
        seed: 42,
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
    assert_eq!(observe_world(app.world_mut(), 360), expected);
}

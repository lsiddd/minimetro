use crate::{
    application::{
        agent::simulator::TICK_DURATION, agent_runtime::AgentStatus, session::SessionAction,
    },
    game::{
        commands::apply_plan,
        maps::MapSelection,
        modes::ModeSelection,
        passengers::PassengerStats,
        state::{GameClock, GameState, command_state, simulation_running},
    },
};
use bevy::{prelude::*, time::TimeUpdateStrategy};
mod recording;
pub use recording::ReplayData;

#[derive(Resource)]
struct Playback {
    data: ReplayData,
    tick: u64,
    finished: bool,
}

pub struct ReplayPlugin(pub ReplayData);

impl Plugin for ReplayPlugin {
    fn build(&self, app: &mut App) {
        metro_sim::configure_seed(app, self.0.seed);
        app.insert_resource(MapSelection {
            selected: self.0.city,
            active: self.0.city,
        })
        .insert_resource(ModeSelection::default())
        .insert_resource(TimeUpdateStrategy::ManualDuration(TICK_DURATION))
        .insert_resource(Playback {
            data: self.0.clone(),
            tick: 0,
            finished: false,
        })
        .insert_resource(AgentStatus {
            available: true,
            enabled: false,
            connected: true,
            message: "REPLAY · ações gravadas, sem inferência".into(),
            ..default()
        })
        .add_systems(Startup, begin)
        .add_systems(First, apply_recorded)
        .add_systems(FixedFirst, count_tick.run_if(simulation_running))
        .add_systems(Last, finish);
    }
}

fn begin(mut actions: MessageWriter<SessionAction>) {
    actions.write(SessionAction::NewGame);
}

fn count_tick(mut playback: ResMut<Playback>) {
    playback.tick += 1;
}

fn apply_recorded(world: &mut World) {
    let state = command_state(
        world.resource::<State<GameState>>(),
        world.resource::<NextState<GameState>>(),
    );
    if !matches!(state, GameState::Playing | GameState::Upgrade) {
        return;
    }
    world.resource_scope(|world, mut playback: Mut<Playback>| {
        if playback.finished {
            return;
        }
        if state == GameState::Upgrade {
            crate::application::session::acknowledge_locomotive(world);
        }
        while playback
            .data
            .decisions
            .front()
            .is_some_and(|(tick, _)| *tick <= playback.tick)
        {
            let (tick, plan) = playback.data.decisions.pop_front().unwrap();
            let outcome = apply_plan(world, &plan);
            let mut status = world.resource_mut::<AgentStatus>();
            status.decisions += 1;
            if !outcome.accepted {
                status.rejected += 1;
                status.message = format!(
                    "REPLAY · tick {tick}: {}",
                    outcome.reason.unwrap_or_default()
                );
            }
        }
    });
}

fn finish(world: &mut World) {
    let terminal = command_state(
        world.resource::<State<GameState>>(),
        world.resource::<NextState<GameState>>(),
    ) == GameState::GameOver;
    let playback = world.resource::<Playback>();
    let end = playback
        .data
        .final_tick
        .is_some_and(|tick| playback.tick >= tick);
    if playback.finished || (!terminal && !end) {
        return;
    }

    // FixedFirst can reach the final tick after this frame's First schedule.
    // Drain its decisions at the boundary, before pausing or advancing again.
    if !terminal {
        apply_recorded(world);
    }
    let score = world.resource::<PassengerStats>().delivered;
    let elapsed = world.resource::<GameClock>().elapsed;
    let mut playback = world.resource_mut::<Playback>();
    playback.finished = true;
    let valid = playback.data.decisions.is_empty()
        && playback
            .data
            .final_tick
            .is_none_or(|end| end == playback.tick)
        && playback
            .data
            .expected_score
            .is_none_or(|expected| expected == score);
    world.resource_mut::<AgentStatus>().message = format!(
        "REPLAY {} · {score} passageiros · {elapsed:.1}s simulados",
        if valid { "CONCLUÍDO" } else { "DIVERGENTE" },
    );
    if !terminal {
        world
            .resource_mut::<NextState<GameState>>()
            .set(GameState::Paused);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{commands::ActionPlan, maps::CityMap, progression::WeeklyProgress};
    use std::collections::VecDeque;

    #[test]
    fn playback_applies_a_recorded_weekly_choice_at_the_receipt_tick() {
        use crate::game::{commands::GameCommand, fleet::Fleet, progression::Upgrade};
        let mut app = crate::build_headless_app();
        app.add_plugins(ReplayPlugin(ReplayData {
            seed: 42,
            city: CityMap::London,
            decisions: VecDeque::new(),
            final_tick: None,
            expected_score: None,
        }));
        for _ in 0..3 {
            app.update();
        }
        app.insert_resource(State::new(GameState::Upgrade));
        let mut weekly = app.world_mut().resource_mut::<WeeklyProgress>();
        weekly.offers = Some([Upgrade::Carriage, Upgrade::Tunnels]);
        weekly.locomotive_pending = true;
        let mut playback = app.world_mut().resource_mut::<Playback>();
        let tick = playback.tick;
        playback.data.decisions.push_back((
            tick,
            ActionPlan {
                actions: vec![GameCommand::ChooseUpgrade { index: 0 }],
            },
        ));
        let before = app.world().resource::<Fleet>().carriages;
        apply_recorded(app.world_mut());
        assert_eq!(app.world().resource::<Fleet>().carriages, before + 1);
        assert_eq!(app.world().resource::<Playback>().tick, tick);
        assert_eq!(app.world().resource::<AgentStatus>().rejected, 0);
    }

    #[test]
    fn playback_applies_final_boundary_decisions_without_advancing_an_extra_tick() {
        use crate::{application::agent::observe_world, game::commands::GameCommand};

        for final_tick in [0, 5] {
            let plan = ActionPlan {
                actions: vec![GameCommand::SetLine {
                    line: 0,
                    stops: vec![1, 2],
                    closed: false,
                }],
            };
            let mut app = crate::build_headless_app();
            app.add_plugins(ReplayPlugin(ReplayData {
                seed: 42,
                city: CityMap::London,
                decisions: VecDeque::from([(final_tick, plan)]),
                final_tick: Some(final_tick),
                expected_score: Some(0),
            }));
            for _ in 0..12 {
                app.update();
            }
            assert_eq!(app.world().resource::<Playback>().tick, final_tick);
            assert_eq!(app.world().resource::<AgentStatus>().decisions, 1);
            assert_eq!(
                observe_world(app.world_mut(), final_tick).lines[0].stops,
                [1, 2]
            );
            assert!(
                app.world()
                    .resource::<AgentStatus>()
                    .message
                    .contains("CONCLUÍDO")
            );
        }
    }

    #[test]
    fn playback_uses_engine_commands_without_advancing_before_tick_zero() {
        let data = ReplayData {
            seed: 42,
            city: CityMap::London,
            decisions: VecDeque::from([(
                0,
                ActionPlan {
                    actions: vec![crate::game::commands::GameCommand::Wait],
                },
            )]),
            final_tick: Some(5),
            expected_score: Some(0),
        };
        let mut app = crate::build_headless_app();
        app.add_plugins(ReplayPlugin(data));
        for _ in 0..12 {
            app.update();
        }
        assert_eq!(app.world().resource::<AgentStatus>().decisions, 1);
        assert!(app.world().resource::<Playback>().finished);
        assert_eq!(
            *app.world().resource::<State<GameState>>().get(),
            GameState::Paused
        );
    }
}

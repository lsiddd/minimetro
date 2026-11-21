use crate::{
    application::{agent_runtime::AgentStatus, session::SessionAction},
    game::{
        commands::{ActionPlan, apply_plan},
        maps::{CityMap, MapSelection},
        passengers::{PassengerDemand, PassengerStats},
        progression::WeeklyProgress,
        random::SessionSeed,
        state::{GameClock, GameState, command_state, simulation_running},
        stations::CityGenerator,
    },
};
use bevy::{prelude::*, time::TimeUpdateStrategy};
use serde_json::Value;
use std::{collections::VecDeque, path::Path, time::Duration};

#[derive(Debug, Clone)]
pub struct ReplayData {
    pub seed: u64,
    pub decisions: VecDeque<(u64, ActionPlan)>,
    pub final_tick: Option<u64>,
    pub expected_score: Option<u64>,
}

impl ReplayData {
    pub fn load(path: &Path) -> Result<Self, String> {
        let source = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let mut replay = Self {
            seed: 0,
            decisions: VecDeque::new(),
            final_tick: None,
            expected_score: None,
        };
        let mut header = false;
        let mut last_tick = 0;
        for (line, text) in source
            .lines()
            .enumerate()
            .filter(|(_, text)| !text.trim().is_empty())
        {
            let value: Value =
                serde_json::from_str(text).map_err(|e| format!("Replay line {}: {e}", line + 1))?;
            match value["type"].as_str() {
                Some("episode") if !header && replay.decisions.is_empty() => {
                    if value["schema_version"].as_u64() != Some(1) {
                        return Err("Unsupported replay version".into());
                    }
                    if value["map"]
                        .as_str()
                        .is_some_and(|map| !map.eq_ignore_ascii_case("london"))
                        || value["mode"]
                            .as_str()
                            .is_some_and(|mode| !mode.eq_ignore_ascii_case("normal"))
                    {
                        return Err("Replay currently supports London/Normal".into());
                    }
                    replay.seed = value["seed"].as_u64().ok_or("Replay is missing its seed")?;
                    header = true;
                }
                Some("decision") if header => {
                    let tick = value["tick"]
                        .as_u64()
                        .ok_or("Replay decision is missing its tick")?;
                    if tick < last_tick {
                        return Err("Replay decisions must be ordered by tick".into());
                    }
                    last_tick = tick;
                    let raw = &value["plan"];
                    let plan = if raw.is_array() {
                        serde_json::json!({"actions":raw})
                    } else {
                        raw.clone()
                    };
                    let plan: ActionPlan =
                        serde_json::from_value(plan).map_err(|e| format!("Replay plan: {e}"))?;
                    if plan.actions.len() > 3 {
                        return Err("Replay plan exceeds three actions".into());
                    }
                    replay.decisions.push_back((tick, plan));
                }
                Some("result") if header => {
                    replay.final_tick = value["tick"].as_u64().or_else(|| value["ticks"].as_u64());
                    replay.expected_score = value["score"].as_u64().or_else(|| {
                        value["score"]
                            .as_f64()
                            .filter(|score| {
                                score.is_finite()
                                    && *score >= 0.
                                    && score.fract() == 0.
                                    && *score < u64::MAX as f64
                            })
                            .map(|score| score as u64)
                    });
                }
                _ => return Err(format!("Unexpected replay record at line {}", line + 1)),
            }
        }
        if !header {
            return Err("Replay has no episode header".into());
        }
        if replay.final_tick.is_some_and(|tick| tick < last_tick) {
            return Err("Replay ends before its last decision".into());
        }
        Ok(replay)
    }
}

#[derive(Resource)]
struct Playback {
    data: ReplayData,
    tick: u64,
    finished: bool,
}

pub struct ReplayPlugin(pub ReplayData);

impl Plugin for ReplayPlugin {
    fn build(&self, app: &mut App) {
        let seed = self.0.seed;
        app.insert_resource(SessionSeed(Some(seed)))
            .insert_resource(CityGenerator::seeded(seed))
            .insert_resource(PassengerDemand::seeded(seed))
            .insert_resource(WeeklyProgress::seeded(seed))
            .insert_resource(MapSelection {
                selected: CityMap::London,
                active: CityMap::London,
            })
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_nanos(
                16_666_667,
            )))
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

    #[test]
    fn playback_applies_a_recorded_weekly_choice_at_the_receipt_tick() {
        use crate::game::{commands::GameCommand, fleet::Fleet, progression::Upgrade};
        let mut app = crate::build_headless_app();
        app.add_plugins(ReplayPlugin(ReplayData {
            seed: 42,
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

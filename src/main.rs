//! Desktop entry point. Optional learning tools never touch the desktop save.
use bevy::prelude::*;
use metro_sim::configure_seed;
use mini_metro::{
    application::session::SessionAction,
    game::maps::{CityMap, MapSelection},
    platform::agent::{AgentConfig, AgentPlugin, ReplayData, ReplayPlugin},
};
use std::{
    path::PathBuf,
    process::{Child, Command},
    time::Duration,
};

#[derive(Default)]
struct Options {
    seed: Option<u64>,
    socket: Option<PathBuf>,
    model: Option<PathBuf>,
    agent_city: Option<CityMap>,
    agent_budget: Option<Duration>,
    python: Option<PathBuf>,
    replay: Option<PathBuf>,
    human_panel: Option<PathBuf>,
    participant: Option<String>,
}

struct AgentProcess {
    child: Child,
    socket: PathBuf,
}
impl Drop for AgentProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_file(&self.socket);
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

fn parse_options(mut args: impl Iterator<Item = String>) -> Result<Option<Options>, String> {
    let mut options = Options::default();
    while let Some(arg) = args.next() {
        if matches!(arg.as_str(), "--help" | "-h") {
            println!(
                "mini-metro [--seed N] [--agent-model CHECKPOINT [--agent-python PYTHON] | --agent-socket PATH] [--agent-city CITY] [--agent-budget-ms N] [--replay EPISODE.jsonl] [--human-panel DIRECTORY --participant p001 --seed N]\n--agent-budget-ms aceita de 1 a 60000 ms por decisão (padrão 200).\nA alterna o agente durante a partida. Treino/painel: minimetro-agent --help"
            );
            return Ok(None);
        }
        let value = args
            .next()
            .ok_or_else(|| format!("Missing value for {arg}"))?;
        match arg.as_str() {
            "--human-panel" => options.human_panel = Some(value.into()),
            "--participant" => options.participant = Some(value),
            "--seed" => options.seed = Some(value.parse().map_err(|_| "Invalid seed")?),
            "--agent-city" => {
                options.agent_city = Some(
                    value
                        .parse()
                        .map_err(|e| format!("Invalid agent city: {e}"))?,
                )
            }
            "--agent-budget-ms" => {
                let ms = value
                    .parse::<u64>()
                    .ok()
                    .filter(|v| (1..=60_000).contains(v))
                    .ok_or("--agent-budget-ms requires an integer in 1..=60000")?;
                options.agent_budget = Some(Duration::from_millis(ms));
            }
            "--agent-model" => options.model = Some(value.into()),
            "--agent-socket" => options.socket = Some(value.into()),
            "--agent-python" => options.python = Some(value.into()),
            "--replay" => options.replay = Some(value.into()),
            _ => return Err(format!("Unknown option {arg}; see --help")),
        }
    }
    if options.participant.is_some() != options.human_panel.is_some()
        || options.human_panel.is_some()
            && (options.seed.is_none()
                || options.model.is_some()
                || options.socket.is_some()
                || options.replay.is_some()
                || options.agent_city.is_some()
                || options.agent_budget.is_some()
                || options.python.is_some())
    {
        return Err("the volunteer panel requires --human-panel, --participant and --seed together, with manual controls".into());
    }
    if options.replay.is_some() && (options.model.is_some() || options.socket.is_some()) {
        return Err("Use either replay or a live agent".into());
    }
    if options.model.is_some() && options.socket.is_some() {
        return Err(
            "Use --agent-model to start a service, or --agent-socket to connect to one".into(),
        );
    }
    if options.agent_city.is_some() && options.model.is_none() && options.socket.is_none() {
        return Err("--agent-city requires a live --agent-model or --agent-socket".into());
    }
    if options.agent_budget.is_some() && options.model.is_none() && options.socket.is_none() {
        return Err("--agent-budget-ms requires a live --agent-model or --agent-socket".into());
    }
    Ok(Some(options))
}

fn run() -> Result<(), String> {
    let Some(mut options) = parse_options(std::env::args().skip(1))? else {
        return Ok(());
    };
    let replay = options
        .replay
        .as_deref()
        .map(ReplayData::load)
        .transpose()?;
    let mut service = None;
    if let Some(model) = options.model {
        if !model.is_file() {
            return Err(format!("Checkpoint does not exist: {}", model.display()));
        }
        let socket =
            std::env::temp_dir().join(format!("minimetro-agent-{}.sock", std::process::id()));
        let python = options.python.unwrap_or_else(|| {
            let local = PathBuf::from(".venv/bin/python");
            if local.is_file() {
                local
            } else {
                "python3".into()
            }
        });
        let child = Command::new(python)
            .args(["-m", "minimetro_agent", "serve", "--checkpoint"])
            .arg(model)
            .arg("--socket")
            .arg(&socket)
            .spawn()
            .map_err(|e| format!("Could not start the Python agent: {e}"))?;
        service = Some(AgentProcess {
            child,
            socket: socket.clone(),
        });
        options.socket = Some(socket);
    }
    let human_attempt = options
        .human_panel
        .as_ref()
        .map(|root| {
            mini_metro::platform::human_panel::HumanAttempt::reserve(
                root,
                options.participant.as_deref().unwrap(),
                options.seed.unwrap(),
            )
        })
        .transpose()
        .map_err(|e| e.to_string())?;
    let mut app = mini_metro::build_app();
    if let Some(attempt) = human_attempt {
        mini_metro::platform::human_panel::configure(&mut app, attempt);
        app.add_plugins(mini_metro::platform::focus::FocusPausePlugin);
    } else if let Some(replay) = replay {
        app.add_plugins(ReplayPlugin(replay));
    } else if let Some(socket) = options.socket {
        let seed = options.seed.unwrap_or(42);
        configure_seed(&mut app, seed);
        let city = options.agent_city.unwrap_or(CityMap::London);
        let mut config = AgentConfig::at(socket);
        if let Some(budget) = options.agent_budget {
            config.budget = budget;
        }
        app.insert_resource(MapSelection {
            selected: city,
            active: city,
        })
        .add_plugins((
            mini_metro::platform::preferences::PreferencesPlugin,
            AgentPlugin(config),
        ))
        .add_systems(Startup, |mut actions: MessageWriter<SessionAction>| {
            actions.write(SessionAction::NewGame);
        });
    } else {
        if let Some(seed) = options.seed {
            configure_seed(&mut app, seed);
        }
        app.add_plugins(mini_metro::platform::DesktopPlugin);
    }
    app.run();
    drop(service);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mini_metro::game::{
        passengers::PassengerDemand, progression::WeeklyProgress, random::SessionSeed,
        stations::CityGenerator,
    };

    #[test]
    fn live_agent_city_is_validated_before_starting_a_process_or_window() {
        let parse = |args: &[&str]| parse_options(args.iter().map(|s| s.to_string()));
        for option in ["--agent-model", "--agent-socket"] {
            let options = parse(&[option, "path", "--agent-city", "Shanghai"])
                .unwrap()
                .unwrap();
            assert_eq!(options.agent_city, Some(CityMap::Shanghai));
            assert!(
                parse(&[option, "path"])
                    .unwrap()
                    .unwrap()
                    .agent_city
                    .is_none()
            );
            assert!(parse(&[option, "path", "--agent-city", "Bogus"]).is_err());
        }
        assert!(parse(&["--agent-city", "Shanghai"]).is_err());
        assert!(parse(&["--replay", "episode.jsonl", "--agent-city", "Paris"]).is_err());
    }

    #[test]
    fn live_agent_budget_matches_the_service_range() {
        let parse = |args: &[&str]| parse_options(args.iter().map(|s| s.to_string()));
        for option in ["--agent-model", "--agent-socket"] {
            let defaults = parse(&[option, "path"]).unwrap().unwrap();
            assert!(defaults.agent_budget.is_none());
            for ms in [1, 3000, 60_000] {
                let options = parse(&[option, "path", "--agent-budget-ms", &ms.to_string()])
                    .unwrap()
                    .unwrap();
                assert_eq!(options.agent_budget, Some(Duration::from_millis(ms)));
            }
            for ms in ["0", "-1", "0.5", "60001", "NaN"] {
                assert!(parse(&[option, "path", "--agent-budget-ms", ms]).is_err());
            }
        }
        assert!(parse(&["--agent-budget-ms", "500"]).is_err());
        assert!(parse(&["--replay", "episode.jsonl", "--agent-budget-ms", "500"]).is_err());
    }

    #[test]
    fn human_panel_is_exclusive_to_unassisted_play() {
        let args = [
            "--human-panel",
            "synthetic-panel",
            "--participant",
            "p001",
            "--seed",
            "890001",
        ];
        assert!(parse_options(args.iter().map(|s| s.to_string())).is_ok());
        for key in [
            "--agent-city",
            "--agent-budget-ms",
            "--agent-python",
            "--agent-model",
            "--agent-socket",
            "--replay",
        ] {
            let invalid = args.into_iter().chain([key, "test"]).map(String::from);
            assert!(parse_options(invalid).is_err());
        }
        assert!(parse_options(["--human-panel", "test"].into_iter().map(String::from)).is_err());
        assert!(parse_options(args[..4].iter().map(|s| s.to_string())).is_err());
    }

    #[test]
    fn desktop_seed_replaces_every_seeded_resource() {
        let mut app = App::new();
        for seed in [42, 7] {
            configure_seed(&mut app, seed);
            let world = app.world();
            assert_eq!(world.resource::<SessionSeed>().0, Some(seed));
            assert_eq!(
                ron::to_string(world.resource::<CityGenerator>()).unwrap(),
                ron::to_string(&CityGenerator::seeded(seed)).unwrap()
            );
            assert_eq!(
                ron::to_string(world.resource::<PassengerDemand>()).unwrap(),
                ron::to_string(&PassengerDemand::seeded(seed)).unwrap()
            );
            assert_eq!(
                ron::to_string(world.resource::<WeeklyProgress>()).unwrap(),
                ron::to_string(&WeeklyProgress::seeded(seed)).unwrap()
            );
        }
    }
}

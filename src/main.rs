//! Desktop entry point. Optional learning tools never touch the desktop save.
use bevy::prelude::*;
use mini_metro::{
    application::session::SessionAction,
    game::{
        maps::{CityMap, MapSelection},
        passengers::PassengerDemand,
        progression::WeeklyProgress,
        random::SessionSeed,
        stations::CityGenerator,
    },
    platform::agent::{AgentConfig, AgentPlugin, ReplayData, ReplayPlugin},
};
use std::{
    path::PathBuf,
    process::{Child, Command},
};

#[derive(Default)]
struct Options {
    seed: Option<u64>,
    socket: Option<PathBuf>,
    model: Option<PathBuf>,
    python: Option<PathBuf>,
    replay: Option<PathBuf>,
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

fn run() -> Result<(), String> {
    let mut options = Options::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if matches!(arg.as_str(), "--help" | "-h") {
            println!(
                "mini-metro [--seed N] [--agent-model CHECKPOINT [--agent-python PYTHON] | --agent-socket PATH] [--replay EPISODE.jsonl]\nA alterna o agente durante a partida. Treino/painel: minimetro-agent --help"
            );
            return Ok(());
        }
        let value = args
            .next()
            .ok_or_else(|| format!("Missing value for {arg}"))?;
        match arg.as_str() {
            "--seed" => options.seed = Some(value.parse().map_err(|_| "Invalid seed")?),
            "--agent-model" => options.model = Some(value.into()),
            "--agent-socket" => options.socket = Some(value.into()),
            "--agent-python" => options.python = Some(value.into()),
            "--replay" => options.replay = Some(value.into()),
            _ => return Err(format!("Unknown option {arg}; see --help")),
        }
    }
    if options.replay.is_some() && (options.model.is_some() || options.socket.is_some()) {
        return Err("Use either replay or a live agent".into());
    }
    if options.model.is_some() && options.socket.is_some() {
        return Err(
            "Use --agent-model to start a service, or --agent-socket to connect to one".into(),
        );
    }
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
    let mut app = mini_metro::build_app();
    if let Some(replay) = replay {
        app.add_plugins(ReplayPlugin(replay));
    } else if let Some(socket) = options.socket {
        let seed = options.seed.unwrap_or(42);
        seed_app(&mut app, seed);
        app.insert_resource(MapSelection {
            selected: CityMap::London,
            active: CityMap::London,
        })
        .add_plugins((
            mini_metro::platform::preferences::PreferencesPlugin,
            AgentPlugin(AgentConfig::at(socket)),
        ))
        .add_systems(Startup, |mut actions: MessageWriter<SessionAction>| {
            actions.write(SessionAction::NewGame);
        });
    } else {
        if let Some(seed) = options.seed {
            seed_app(&mut app, seed);
        }
        app.add_plugins(mini_metro::platform::DesktopPlugin);
    }
    app.run();
    drop(service);
    Ok(())
}

fn seed_app(app: &mut App, seed: u64) {
    app.insert_resource(SessionSeed(Some(seed)))
        .insert_resource(CityGenerator::seeded(seed))
        .insert_resource(PassengerDemand::seeded(seed))
        .insert_resource(WeeklyProgress::seeded(seed));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn desktop_seed_replaces_every_seeded_resource() {
        let mut app = App::new();
        for seed in [42, 7] {
            seed_app(&mut app, seed);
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

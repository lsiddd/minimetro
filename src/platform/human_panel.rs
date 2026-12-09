//! First-attempt records for a volunteer playing the normal graphical client.
use crate::{
    application::session::{SessionAction, SessionReset},
    game::{
        RULES_VERSION,
        maps::{CityMap, MapSelection},
        modes::{GameMode, ModeSelection},
        passengers::PassengerStats,
        random::SessionSeed,
        records::ScoreScope,
        state::{GameClock, GameResult, LifecycleSet},
    },
};
use bevy::{app::OnAppExitSystems, ecs::system::SystemParam, prelude::*};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::{self, Write},
    path::Path,
};

const FIRST: u64 = 890001;
const LAST: u64 = 890032;

#[derive(Resource)]
pub struct HumanAttempt {
    journal: File,
    seed: u64,
    phase: Phase,
}

#[derive(PartialEq)]
enum Phase {
    Reserved,
    Playing,
    Sealed,
}

fn append(journal: &mut File, event: Value) -> io::Result<()> {
    let mut line = serde_json::to_vec(&event)?;
    line.push(b'\n');
    journal.write_all(&line)?;
    journal.sync_all()
}

impl HumanAttempt {
    /// Reserve the participant and seed before the city becomes visible.
    pub fn reserve(root: &Path, participant: &str, seed: u64) -> io::Result<Self> {
        if !participant.strip_prefix('p').is_some_and(|digits| {
            (3..=6).contains(&digits.len()) && digits.bytes().all(|c| c.is_ascii_digit())
        }) || !(FIRST..=LAST).contains(&seed)
        {
            return Err(io::Error::other(
                "use a pseudonym p followed by 3–6 digits and an official seed 890001–890032",
            ));
        }
        let dir = root.join(participant);
        fs::create_dir_all(&dir)?;
        let path = dir.join(format!("{seed}.jsonl"));
        let mut journal = File::create_new(&path)
            .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        append(
            &mut journal,
            json!({
                "event":"reserved", "schema":1, "participant":participant, "seed":seed,
                "map":"London", "mode":"Normal", "rules":RULES_VERSION, "input":"manual_desktop"
            }),
        )?;
        Ok(Self {
            journal,
            seed,
            phase: Phase::Reserved,
        })
    }

    fn record(&mut self, next: Phase, event: Value) {
        if self.phase == Phase::Sealed {
            return;
        }
        if let Err(err) = append(&mut self.journal, event) {
            error!("Could not record the volunteer attempt: {err}");
            self.phase = Phase::Sealed;
        } else {
            self.phase = next;
        }
    }
}

#[derive(SystemParam)]
struct Conditions<'w> {
    map: Res<'w, MapSelection>,
    mode: Res<'w, ModeSelection>,
    scope: Res<'w, ScoreScope>,
    seed: Res<'w, SessionSeed>,
}

impl Conditions<'_> {
    fn matches(&self, seed: u64) -> bool {
        self.map.active == CityMap::London
            && self.mode.active == GameMode::Normal
            && self.scope.daily.is_none()
            && self.seed.0 == Some(seed)
    }
}

fn reset(_: On<SessionReset>, mut attempt: ResMut<HumanAttempt>, game: Conditions) {
    match attempt.phase {
        Phase::Reserved if game.matches(attempt.seed) => {
            attempt.record(Phase::Playing, json!({"event":"started"}));
        }
        Phase::Reserved => attempt.record(Phase::Sealed, json!({"event":"invalid_conditions"})),
        Phase::Playing => attempt.record(Phase::Sealed, json!({"event":"restarted"})),
        Phase::Sealed => {}
    }
}

fn terminal(
    mut attempt: ResMut<HumanAttempt>,
    game: Conditions,
    result: Res<GameResult>,
    stats: Res<PassengerStats>,
    clock: Res<GameClock>,
) {
    if attempt.phase != Phase::Playing || result.station.is_none() {
        return;
    }
    if game.matches(attempt.seed) && result.delivered == stats.delivered {
        attempt.record(
            Phase::Sealed,
            json!({
                "event":"terminal", "cause":"overcrowding", "score":result.delivered,
                "elapsed_seconds":clock.elapsed
            }),
        );
    } else {
        attempt.record(Phase::Sealed, json!({"event":"invalid_conditions"}));
    }
}

fn exit(mut attempts: ResMut<HumanAttempt>, mut exits: MessageReader<AppExit>) {
    if exits.read().next().is_some() {
        attempts.record(Phase::Sealed, json!({"event":"interrupted"}));
    }
}

pub fn configure(app: &mut App, attempt: HumanAttempt) {
    metro_sim::configure_seed(app, attempt.seed);
    app.insert_resource(MapSelection {
        selected: CityMap::London,
        active: CityMap::London,
    })
    .insert_resource(ModeSelection {
        selected: GameMode::Normal,
        active: GameMode::Normal,
    })
    .insert_resource(attempt)
    .add_observer(reset)
    .add_systems(Startup, |mut commands: MessageWriter<SessionAction>| {
        commands.write(SessionAction::NewGame);
    })
    .add_systems(FixedUpdate, terminal.after(LifecycleSet))
    .add_systems(Last, exit.in_set(OnAppExitSystems));
}

#[cfg(test)]
mod tests;

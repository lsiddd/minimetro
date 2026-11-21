//! One resumable session, atomically replaced on desktop exit and during play.
use crate::{
    application::session::{SessionAction, SessionReset},
    game::state::{GameClock, GameResult, SessionStatus},
};
mod file;
mod snapshot;
use bevy::{
    app::AppExit,
    ecs::message::MessageCursor,
    prelude::*,
    tasks::{IoTaskPool, Task, futures::check_ready},
};
use snapshot::Snapshot;
use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
};

/// Synchronously write a validated session to an explicit isolated destination.
/// Useful for checkpoints and failure diagnostics in device-free hosts.
pub fn save_session(world: &mut World, path: &std::path::Path) -> Result<(), String> {
    let snapshot = Snapshot::capture(world);
    file::write(path, &snapshot, &Arc::new(Mutex::new(0)), 0).map(|_| ())
}

/// Restore an explicit checkpoint, frozen at the menu until Resume is requested.
pub fn load_session(world: &mut World, path: &std::path::Path) -> Result<bool, String> {
    if let Some(snapshot) = file::load(path)? {
        snapshot.restore(world);
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Desktop-only persistence; library fixtures do not access a user's save file.
pub struct SessionPersistencePlugin {
    path: Option<PathBuf>,
}
impl Default for SessionPersistencePlugin {
    fn default() -> Self {
        Self {
            path: crate::platform::preferences::config_path()
                .map(|path| path.with_file_name("session.ron")),
        }
    }
}
impl SessionPersistencePlugin {
    pub fn at(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }
}
impl Plugin for SessionPersistencePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<crate::application::session::PersistenceRecovery>()
            .insert_resource(Store {
                path: self.path.clone(),
                ..default()
            })
            // Initial station and rendering setup must finish before replacement.
            .add_systems(PostStartup, load)
            .add_observer(recover)
            .add_observer(|_: On<SessionReset>, mut store: ResMut<Store>| store.new_game = true)
            .add_systems(Last, update);
    }
}
#[derive(Resource, Default)]
struct Store {
    path: Option<PathBuf>,
    revision: Arc<Mutex<u64>>,
    task: Option<Task<Result<bool, String>>>,
    actions: MessageCursor<SessionAction>,
    exits: MessageCursor<AppExit>,
    last_save: f64,
    last_elapsed: f64,
    blocked: bool,
    reported: bool,
    defeated: bool,
    new_game: bool,
}
fn notice(world: &mut World, message: String) {
    warn!("{message}");
    world.trigger(crate::application::Notification(message));
}
fn load(world: &mut World) {
    world.resource_scope(|world, mut store: Mut<Store>| {
        let Some(path) = &store.path else {
            return;
        };
        match file::load(path) {
            Ok(Some(snapshot)) => {
                snapshot.restore(world);
                store.last_elapsed = world.resource::<GameClock>().elapsed;
                info!("Saved session restored; waiting for Continue");
            }
            Ok(None) => {}
            Err(error) => {
                store.blocked = true;
                world
                    .resource_mut::<crate::application::session::PersistenceRecovery>()
                    .session = true;
                notice(
                    world,
                    format!("Não foi possível carregar a partida; arquivo preservado: {error}"),
                );
            }
        }
    });
}
/// Move the old bytes to a unique sibling. A collision never overwrites an archive.
/// Recovery is only called through the explicit RecoverPersistence action.
pub(crate) fn archive_preserving(path: &std::path::Path) -> Result<PathBuf, String> {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_millis();
    for sequence in 0..1000 {
        let archive = path.with_extension(format!("recovered-{stamp}-{sequence}"));
        if archive.exists() {
            continue;
        }
        // A hard link atomically refuses an existing destination and preserves
        // the old contents if removal fails. Both paths are on the same volume.
        std::fs::hard_link(path, &archive).map_err(|e| e.to_string())?;
        std::fs::remove_file(path).map_err(|e| e.to_string())?;
        return Ok(archive);
    }
    Err("Não foi possível escolher um nome de arquivo de recuperação".to_owned())
}
fn recover(_: On<crate::application::session::RecoverPersistence>, mut commands: Commands) {
    commands.queue(recover_world);
}
fn recover_world(world: &mut World) {
    world.resource_scope(|world, mut store: Mut<Store>| {
        if !store.blocked {
            return;
        }
        let Some(path) = store.path.clone() else {
            return;
        };
        match archive_preserving(&path) {
            Ok(archive) => {
                let mut revision = store.revision.lock().unwrap();
                *revision = revision.wrapping_add(1);
                drop(revision);
                store.task = None;
                store.blocked = false;
                store.reported = false;
                store.new_game = world.resource::<SessionStatus>().started;
                world
                    .resource_mut::<crate::application::session::PersistenceRecovery>()
                    .session = false;
                notice(
                    world,
                    format!(
                        "Partida anterior arquivada em {}. Uma nova partida pode ser salva.",
                        archive.display()
                    ),
                );
            }
            Err(error) => notice(
                world,
                format!("Não foi possível arquivar a partida: {error}"),
            ),
        }
    });
}

fn update(world: &mut World) {
    world.resource_scope(|world, mut store: Mut<Store>| {
        let Some(path) = store.path.clone() else {
            return;
        };
        if store.blocked {
            return;
        }
        if let Some(result) = store.task.as_mut().and_then(check_ready) {
            store.task = None;
            if let Err(error) = result
                && !store.reported
            {
                store.reported = true;
                notice(world, format!("Não foi possível salvar a partida: {error}"));
            }
        }
        let actions = store
            .actions
            .read(world.resource::<Messages<SessionAction>>())
            .copied()
            .collect::<Vec<_>>();
        let exiting = store
            .exits
            .read(world.resource::<Messages<AppExit>>())
            .next()
            .is_some();
        if !world.resource::<SessionStatus>().started {
            return;
        }
        let defeated = world.resource::<GameResult>().station.is_some();
        let new_game = std::mem::take(&mut store.new_game);
        if new_game || (defeated && !store.defeated) {
            // The shared gate makes invalidation and publishing indivisible.
            let removal = file::invalidate(&path, &store.revision);
            store.task = None;
            if let Err(error) = removal {
                notice(
                    world,
                    format!("Não foi possível substituir a partida salva: {error}"),
                );
            }
        }
        store.defeated = defeated;
        if defeated {
            return;
        }
        let boundary = new_game
            || actions.iter().any(|action| {
                matches!(
                    action,
                    SessionAction::Menu
                        | SessionAction::Pause
                        | SessionAction::ChooseUpgrade(_)
                        | SessionAction::ContinueEndless
                )
            });
        let now = world.resource::<Time<Real>>().elapsed_secs_f64();
        let elapsed = world.resource::<GameClock>().elapsed;
        if !exiting
            && !boundary
            && (store.task.is_some()
                || now - store.last_save < 15.
                || elapsed == store.last_elapsed)
        {
            return;
        }
        let snapshot = Snapshot::capture(world);
        let revision = {
            let mut current = store.revision.lock().unwrap();
            *current = current.wrapping_add(1);
            *current
        };
        store.last_save = now;
        store.last_elapsed = elapsed;
        let gate = store.revision.clone();
        if exiting {
            store.task = None;
            if let Err(error) = file::write(&path, &snapshot, &gate, revision) {
                notice(
                    world,
                    format!("Não foi possível salvar a partida ao sair: {error}"),
                );
            }
        } else {
            store.task = Some(
                IoTaskPool::get()
                    .spawn(async move { file::write(&path, &snapshot, &gate, revision) }),
            );
        }
    });
}

#[cfg(test)]
mod tests;

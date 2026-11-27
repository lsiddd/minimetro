//! One resumable session, atomically replaced on desktop exit and during play.
use crate::{
    application::session::{SessionAction, SessionReset},
    game::state::{GameClock, GameResult, SessionStatus},
};
mod file;
mod snapshot;
use bevy::{
    app::{AppExit, OnAppExitSystems},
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
            path: super::local_files::config_directory()
                .map(|directory| directory.join("session.ron")),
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
            .add_systems(Last, update.in_set(OnAppExitSystems));
    }
}
const AUTOSAVE_SECONDS: f64 = 15.;

#[derive(Resource, Default)]
struct Store {
    path: Option<PathBuf>,
    revision: Arc<Mutex<u64>>,
    task: Option<Task<Result<bool, String>>>,
    actions: MessageCursor<SessionAction>,
    exits: MessageCursor<AppExit>,
    last_save: f64,
    last_elapsed: Option<f64>,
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
                store.last_elapsed = Some(world.resource::<GameClock>().elapsed);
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
        match super::local_files::archive_preserving(&path) {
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
            match result {
                Ok(true) => store.reported = false,
                Ok(false) => {}
                Err(error) => {
                    store.last_elapsed = None;
                    if !store.reported {
                        store.reported = true;
                        notice(world, format!("Não foi possível salvar a partida: {error}"));
                    }
                }
            }
        }
        let mut boundary = false;
        for action in store
            .actions
            .read(world.resource::<Messages<SessionAction>>())
        {
            boundary |= matches!(
                action,
                SessionAction::Menu
                    | SessionAction::Pause
                    | SessionAction::ChooseUpgrade(_)
                    | SessionAction::ContinueEndless
            );
        }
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
        let now = world.resource::<Time<Real>>().elapsed_secs_f64();
        if defeated {
            if !store.defeated
                || (store.reported && (exiting || now - store.last_save >= AUTOSAVE_SECONDS))
            {
                store.last_save = now;
                store.task = None;
                // A defeat has no replacement snapshot. Invalidate any pending
                // writer under the same lock that removes the defeated session.
                match file::invalidate(&path, &store.revision) {
                    Ok(()) => store.reported = false,
                    Err(error) => {
                        if !store.defeated || !store.reported {
                            notice(
                                world,
                                format!("Não foi possível remover a partida salva: {error}"),
                            );
                        }
                        store.reported = true;
                    }
                }
            }
            store.defeated = true;
            return;
        }
        store.defeated = false;
        let elapsed = world.resource::<GameClock>().elapsed;
        if !exiting
            && !new_game
            && !boundary
            && (store.task.is_some()
                || now - store.last_save < AUTOSAVE_SECONDS
                || Some(elapsed) == store.last_elapsed)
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
        store.last_elapsed = Some(elapsed);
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

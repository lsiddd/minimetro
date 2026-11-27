//! Versioned bounded reads and atomic publication protected against stale writers.
use super::snapshot::Snapshot;
use std::{
    fs::{self, File},
    io::Read,
    path::Path,
    sync::{Arc, Mutex},
};
const HEADER: &str = "minimetro-session-v2\n";
const LIMIT: u64 = 128 * 1024 * 1024;

pub(super) fn load(path: &Path) -> Result<Option<Snapshot>, String> {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.to_string()),
    };
    let mut text = String::new();
    file.take(LIMIT + 1)
        .read_to_string(&mut text)
        .map_err(|e| e.to_string())?;
    if text.len() as u64 > LIMIT {
        return Err("O arquivo excede o tamanho permitido".into());
    }
    let body = text
        .strip_prefix(HEADER)
        .ok_or("Formato de partida desconhecido")?;
    let snapshot: Snapshot = ron::from_str(body).map_err(|e| e.to_string())?;
    snapshot.validate()?;
    Ok(Some(snapshot))
}
pub(super) fn invalidate(path: &Path, gate: &Arc<Mutex<u64>>) -> Result<(), String> {
    let mut revision = gate.lock().unwrap();
    *revision = revision.wrapping_add(1);
    let missing = match fs::remove_file(path) {
        Ok(()) => false,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => true,
        Err(error) => return Err(error.to_string()),
    };
    // Retry the directory flush even if a previous attempt already unlinked the file.
    match crate::platform::local_files::sync_parent(path) {
        Err(error) if missing && error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        result => result.map_err(|e| e.to_string()),
    }
}
pub(super) fn write(
    path: &Path,
    snapshot: &Snapshot,
    gate: &Arc<Mutex<u64>>,
    revision: u64,
) -> Result<bool, String> {
    snapshot.validate()?;
    let text = ron::to_string(snapshot).map_err(|e| e.to_string())?;
    if HEADER.len() + text.len() > LIMIT as usize {
        return Err("A partida excede o tamanho permitido".into());
    }
    let staged = crate::platform::local_files::StagedFile::write(
        path,
        &[HEADER.as_bytes(), text.as_bytes()],
    )
    .map_err(|e| e.to_string())?;
    let current = gate.lock().unwrap();
    if *current != revision {
        return Ok(false);
    }
    staged.publish().map_err(|e| e.to_string())?;
    Ok(true)
}

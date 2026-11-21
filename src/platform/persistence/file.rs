//! Versioned bounded reads and atomic publication protected against stale writers.
use super::snapshot::Snapshot;
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};
const HEADER: &str = "minimetro-session-v2\n";
const LIMIT: u64 = 128 * 1024 * 1024;
static TEMPORARY: AtomicU64 = AtomicU64::new(0);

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
    let mut snapshot: Snapshot = ron::from_str(body).map_err(|e| e.to_string())?;
    snapshot.migrate_legacy_rules()?;
    snapshot.validate()?;
    Ok(Some(snapshot))
}
pub(super) fn invalidate(path: &Path, gate: &Arc<Mutex<u64>>) -> Result<(), String> {
    let mut revision = gate.lock().unwrap();
    *revision = revision.wrapping_add(1);
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.to_string()),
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
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let temporary = path.with_extension(format!(
        "{}.{}.tmp",
        std::process::id(),
        TEMPORARY.fetch_add(1, Ordering::Relaxed)
    ));
    // Failure to acquire a unique temporary must never remove somebody else's file.
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(|e| e.to_string())?;
    let result = (|| -> Result<bool, String> {
        output
            .write_all(HEADER.as_bytes())
            .and_then(|_| output.write_all(text.as_bytes()))
            .and_then(|_| output.sync_all())
            .map_err(|e| e.to_string())?;
        drop(output);
        let current = gate.lock().unwrap();
        if *current != revision {
            return Ok(false);
        }
        fs::rename(&temporary, path).map_err(|e| e.to_string())?;
        Ok(true)
    })();
    if !matches!(result, Ok(true)) {
        let _ = fs::remove_file(&temporary);
    }
    result
}

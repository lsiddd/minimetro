//! File locations and recovery shared by desktop saves and preferences.
use std::path::{Path, PathBuf};

pub(super) fn config_directory() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("MINIMETRO_CONFIG_DIR").filter(|p| !p.is_empty()) {
        return Some(PathBuf::from(path));
    }
    let directory = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".config")))?;
    Some(directory.join("minimetro"))
}

/// Move the old bytes to a unique sibling. A collision never overwrites an archive.
/// Recovery is only called through the explicit RecoverPersistence action.
pub(super) fn archive_preserving(path: &Path) -> Result<PathBuf, String> {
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

//! Desktop storage locations, staged publication, and recovery.
use std::{
    fs::{self, File},
    io::{self, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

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

/// Fully written sibling of the destination. Dropping an unpublished write
/// releases just the temporary file this process created.
pub(super) struct StagedFile<'a> {
    target: &'a Path,
    temporary: PathBuf,
    published: bool,
}

impl<'a> StagedFile<'a> {
    pub(super) fn write(target: &'a Path, chunks: &[&[u8]]) -> io::Result<Self> {
        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        if let Some(parent) = target.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        let (temporary, mut file) = loop {
            let id = SEQUENCE.fetch_add(1, Ordering::Relaxed);
            let path = target.with_added_extension(format!("{}.{}.tmp", std::process::id(), id));
            match File::create_new(&path) {
                Ok(file) => break (path, file),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        };
        let staged = Self {
            target,
            temporary,
            published: false,
        };
        let result = chunks
            .iter()
            .try_for_each(|chunk| file.write_all(chunk))
            .and_then(|()| file.sync_all());
        drop(file);
        result?;
        Ok(staged)
    }

    pub(super) fn publish(mut self) -> io::Result<()> {
        fs::rename(&self.temporary, self.target)?;
        self.published = true;
        Ok(())
    }
}
impl Drop for StagedFile<'_> {
    fn drop(&mut self) {
        if !self.published {
            let _ = fs::remove_file(&self.temporary);
        }
    }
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
        // A hard link atomically refuses an existing destination and preserves
        // the old contents if removal fails. Both paths are on the same volume.
        match fs::hard_link(path, &archive) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.to_string()),
        }
        std::fs::remove_file(path).map_err(|e| e.to_string())?;
        return Ok(archive);
    }
    Err("Não foi possível escolher um nome de arquivo de recuperação".to_owned())
}

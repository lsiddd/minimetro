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

/// Flush the directory entry that names a published, archived or removed file.
#[cfg(unix)]
pub(super) fn sync_parent(path: &Path) -> io::Result<()> {
    let directory = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    File::open(directory)?.sync_all()
}
#[cfg(not(unix))]
pub(super) fn sync_parent(_: &Path) -> io::Result<()> {
    Ok(())
}

fn create_directory(path: &Path) -> io::Result<()> {
    // First-use configuration directories also need a durable entry in their parent.
    let missing: Vec<_> = path
        .ancestors()
        .take_while(|p| !p.as_os_str().is_empty() && !p.is_dir())
        .collect();
    fs::create_dir_all(path)?;
    for directory in missing.into_iter().rev() {
        sync_parent(directory)?;
    }
    Ok(())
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
            create_directory(parent)?;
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
        sync_parent(self.target)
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
    archive_with_sync(path, sync_parent)
}

fn archive_with_sync(
    path: &Path,
    sync: impl Fn(&Path) -> io::Result<()>,
) -> Result<PathBuf, String> {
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
        // Do not unlink the last durable name. If the second flush fails, the
        // archive is already durable and restoring the source lets recovery retry.
        sync(&archive).map_err(|e| e.to_string())?;
        fs::remove_file(path).map_err(|e| e.to_string())?;
        if let Err(error) = sync(path) {
            if let Err(restore) = fs::hard_link(&archive, path) {
                return Err(format!(
                    "{error}; {}: {restore}; arquivo preservado em {}",
                    path.display(),
                    archive.display()
                ));
            }
            return Err(error.to_string());
        }
        return Ok(archive);
    }
    Err("Não foi possível escolher um nome de arquivo de recuperação".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn a_failed_directory_flush_preserves_the_source_and_allows_recovery_to_retry() {
        for fail_at in [1, 2] {
            let root = std::env::temp_dir().join(format!(
                "minimetro-archive-sync-{}-{fail_at}",
                std::process::id()
            ));
            let source = root.join("nested/config/session.ron");
            StagedFile::write(&source, &[b"old session"])
                .unwrap()
                .publish()
                .unwrap();

            let attempts = Cell::new(0);
            let result = archive_with_sync(&source, |entry| {
                let step = attempts.get() + 1;
                attempts.set(step);
                if step == 1 {
                    assert_ne!(entry, source);
                    assert_eq!(fs::read(entry).unwrap(), b"old session");
                    assert!(source.exists());
                } else {
                    assert_eq!(entry, source);
                    assert!(!source.exists());
                }
                if step == fail_at {
                    Err(io::Error::other("directory flush failed"))
                } else {
                    sync_parent(entry)
                }
            });
            assert!(result.is_err());
            assert_eq!(attempts.get(), fail_at);
            assert_eq!(fs::read(&source).unwrap(), b"old session");
            let archived = archive_preserving(&source).unwrap();
            assert_eq!(fs::read(archived).unwrap(), b"old session");
            assert!(!source.exists());
            fs::remove_dir_all(root).unwrap();
        }
    }
}

//! All example captures belong to this run, including direct cargo invocations.
use std::{
    path::{Path, PathBuf},
    sync::OnceLock,
};

pub fn path(name: impl AsRef<Path>) -> PathBuf {
    static ROOT: OnceLock<PathBuf> = OnceLock::new();
    let root = ROOT.get_or_init(|| {
        let root = std::env::var_os("MINIMETRO_ARTIFACT_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                std::env::temp_dir().join(format!(
                    "minimetro-{}-{}",
                    std::process::id(),
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap()
                        .as_nanos()
                ))
            });
        std::fs::create_dir_all(&root).expect("Create capture directory");
        println!("Capture directory: {}", root.display());
        root
    });
    root.join(name.as_ref().file_name().expect("Capture filename"))
}

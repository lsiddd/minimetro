//! Export destinations and PNG file writing, separate from GPU capture.
use crate::application::media::{Sample, encode};
use bevy::prelude::Image;
use std::path::{Path, PathBuf};

pub(crate) fn path(extension: &str) -> Result<PathBuf, String> {
    let root = std::env::var_os("MINIMETRO_PHOTO_DIR")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .map(|home| PathBuf::from(home).join("Pictures").join("MiniMetro"))
        })
        .ok_or_else(|| "Defina MINIMETRO_PHOTO_DIR para salvar uma foto".to_owned())?;
    std::fs::create_dir_all(&root)
        .map_err(|e| format!("Não foi possível criar a pasta de fotos: {e}"))?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_nanos();
    Ok(root.join(format!("mini-metro-{stamp}.{extension}")))
}

pub(crate) fn save_png(image: Image, destination: &Path) -> Result<PathBuf, String> {
    image
        .try_into_dynamic()
        .map_err(|e| e.to_string())?
        .save(destination)
        .map_err(|e| e.to_string())?;
    Ok(destination.to_owned())
}

use std::io::Write;

pub(crate) fn write_file(destination: &Path, samples: &[Sample]) -> Result<(), String> {
    let temporary = destination.with_extension("gif.part");
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(|e| e.to_string())?;
    let result = (|| {
        let mut writer = std::io::BufWriter::new(file);
        encode(&mut writer, samples)?;
        writer.flush().map_err(|e| e.to_string())?;
        drop(writer);
        std::fs::rename(&temporary, destination).map_err(|e| e.to_string())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(temporary);
    }
    result
}

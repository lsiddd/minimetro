use bevy::{prelude::*, render::view::screenshot::ScreenshotCaptured};
use std::path::Path;

pub fn save(image: &Image, name: impl AsRef<Path>) {
    let Some(directory) = std::env::var_os("MINIMETRO_ARTIFACT_DIR") else {
        return;
    };
    std::fs::create_dir_all(&directory).expect("Create screenshot directory");
    image
        .clone()
        .try_into_dynamic()
        .expect("Convert screenshot")
        .save(Path::new(&directory).join(name))
        .expect("Save screenshot");
}

pub fn capture(name: &'static str) -> impl Fn(On<ScreenshotCaptured>) {
    move |event| save(&event.image, name)
}

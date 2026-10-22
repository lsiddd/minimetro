//! Small versioned preference file, independent of the simulation and save games.
use crate::application::settings::{Appearance, AudioSettings};
use bevy::prelude::*;
use std::path::PathBuf;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Values {
    sound: bool,
    night: bool,
    alternative_lines: bool,
    records: crate::game::records::Records,
}
impl Values {
    fn parse(text: &str) -> Option<Self> {
        let mut version = None;
        let mut sound = None;
        let mut night = None;
        let mut alternative_lines = false;
        let mut records = crate::game::records::Records::default();
        for line in text.lines() {
            let (key, value) = line.split_once('=')?;
            match key {
                "version" => version = Some(value.parse::<u32>().ok()?),
                "sound" => sound = Some(value.parse::<bool>().ok()?),
                "night" => night = Some(value.parse::<bool>().ok()?),
                "alternative_lines" => alternative_lines = value.parse::<bool>().ok()?,
                "records" => {
                    let scores = value
                        .split(',')
                        .map(str::parse::<u64>)
                        .collect::<Result<Vec<_>, _>>()
                        .ok()?;
                    records.0 = scores.try_into().ok()?;
                }
                _ => {}
            }
        }
        (version == Some(1)).then_some(Self {
            sound: sound?,
            night: night?,
            alternative_lines,
            records,
        })
    }
    fn encode(self) -> String {
        format!(
            "version=1\nsound={}\nnight={}\nalternative_lines={}\nrecords={}\n",
            self.sound,
            self.night,
            self.alternative_lines,
            self.records.0.map(|score| score.to_string()).join(",")
        )
    }
}
#[derive(Resource, Default)]
struct Store {
    path: Option<PathBuf>,
    saved: Option<Values>,
    failed: bool,
}
pub(crate) fn config_path() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("MINIMETRO_CONFIG_DIR").filter(|p| !p.is_empty()) {
        return Some(PathBuf::from(path).join("preferences"));
    }
    let directory = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".config")))?;
    Some(directory.join("minimetro").join("preferences"))
}
pub struct PreferencesPlugin;
impl Plugin for PreferencesPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<crate::game::records::Records>()
            .insert_resource(Store {
                path: config_path(),
                ..default()
            })
            .add_systems(PreStartup, load)
            .add_systems(PostUpdate, save.after(crate::game::records::RecordsUpdate));
    }
}
fn load(
    mut store: ResMut<Store>,
    mut audio: ResMut<AudioSettings>,
    mut appearance: ResMut<Appearance>,
    mut records: ResMut<crate::game::records::Records>,
) {
    let Some(path) = store.path.as_ref() else {
        return;
    };
    match std::fs::read_to_string(path) {
        Ok(text) => {
            if let Some(values) = Values::parse(&text) {
                audio.enabled = values.sound;
                appearance.night = values.night;
                appearance.alternative_lines = values.alternative_lines;
                *records = values.records;
                store.saved = Some(values);
            } else {
                // Preserve unknown future formats and malformed files for recovery.
                store.failed = true;
                warn!("Preferences format was not recognized; keeping session defaults");
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            store.failed = true;
            warn!("Could not read preferences: {error}");
        }
    }
}
fn save(
    mut store: ResMut<Store>,
    audio: Res<AudioSettings>,
    appearance: Res<Appearance>,
    records: Res<crate::game::records::Records>,
) {
    let values = Values {
        sound: audio.enabled,
        night: appearance.night,
        alternative_lines: appearance.alternative_lines,
        records: *records,
    };
    if store.failed || store.saved == Some(values) {
        return;
    }
    let Some(path) = store.path.as_ref() else {
        return;
    };
    let result = (|| -> std::io::Result<()> {
        std::fs::create_dir_all(path.parent().unwrap())?;
        let temporary = path.with_extension(format!("{}.tmp", std::process::id()));
        std::fs::write(&temporary, values.encode())?;
        if let Err(error) = std::fs::rename(&temporary, path) {
            let _ = std::fs::remove_file(&temporary);
            return Err(error);
        }
        Ok(())
    })();
    match result {
        Ok(()) => store.saved = Some(values),
        Err(error) => {
            store.failed = true;
            warn!("Could not save preferences: {error}");
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn fixture(path: PathBuf) -> App {
        let mut app = App::new();
        app.add_plugins(crate::test_support::minimal_plugins())
            .init_resource::<AudioSettings>()
            .init_resource::<Appearance>()
            .init_resource::<crate::game::records::Records>()
            .insert_resource(Store {
                path: Some(path),
                ..default()
            })
            .add_systems(PreStartup, load)
            .add_systems(PostUpdate, save);
        app
    }
    #[test]
    fn changes_survive_a_new_app_and_unknown_files_remain_untouched() {
        let directory =
            std::env::temp_dir().join(format!("minimetro-preferences-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        let path = directory.join("preferences");
        let mut first = fixture(path.clone());
        first.update();
        first.world_mut().resource_mut::<AudioSettings>().enabled = false;
        first.world_mut().resource_mut::<Appearance>().night = true;
        first
            .world_mut()
            .resource_mut::<Appearance>()
            .alternative_lines = true;
        first
            .world_mut()
            .resource_mut::<crate::game::records::Records>()
            .submit(
                crate::game::maps::CityMap::Paris,
                crate::game::modes::GameMode::Extreme,
                432,
            );
        first.update();
        let mut second = fixture(path.clone());
        second.update();
        assert!(!second.world().resource::<AudioSettings>().enabled);
        assert!(second.world().resource::<Appearance>().night);
        assert!(second.world().resource::<Appearance>().alternative_lines);
        assert_eq!(
            second
                .world()
                .resource::<crate::game::records::Records>()
                .best(
                    crate::game::maps::CityMap::Paris,
                    crate::game::modes::GameMode::Extreme
                ),
            Some(432)
        );
        std::fs::write(&path, "version=2\nsound=false\nnight=true\n").unwrap();
        let mut future = fixture(path.clone());
        future.update();
        future.world_mut().resource_mut::<Appearance>().night = true;
        future.update();
        assert!(
            std::fs::read_to_string(path)
                .unwrap()
                .starts_with("version=2")
        );
        std::fs::remove_dir_all(directory).unwrap();
    }
    #[test]
    fn invalid_settings_never_partially_apply() {
        assert!(Values::parse("version=1\nsound=false\nnight=oops\n").is_none());
        assert!(Values::parse("version=1\nsound=false\n").is_none());
        for sound in [true, false] {
            for night in [true, false] {
                let values = Values {
                    sound,
                    night,
                    alternative_lines: false,
                    records: default(),
                };
                assert_eq!(Values::parse(&values.encode()), Some(values));
            }
        }
    }
}

//! Small versioned preference file, independent of the simulation and save games.
use crate::application::settings::{
    Appearance, AudioMode, AudioSettings, Language, UserPreferences,
};
use bevy::{app::AppExit, ecs::system::SystemParam, prelude::*};
use std::path::PathBuf;
#[derive(Clone, Debug, PartialEq, Eq)]
struct Values {
    sound: bool,
    night: bool,
    alternative_lines: bool,
    records: crate::game::records::Records,
    volume: u8,
    audio_mode: AudioMode,
    user: UserPreferences,
    achievement: crate::game::records::AchievementProgress,
    daily: std::collections::BTreeMap<u32, u64>,
}
impl Values {
    fn parse(text: &str) -> Option<Self> {
        let mut version = None;
        let mut sound = None;
        let mut night = None;
        let mut alternative_lines = false;
        let mut records = crate::game::records::Records::default();
        let mut volume = 55;
        let mut audio_mode = AudioMode::Music;
        let mut user = UserPreferences::default();
        let mut achievement = crate::game::records::AchievementProgress::default();
        let mut daily = std::collections::BTreeMap::new();
        for line in text.lines() {
            let (key, value) = line.split_once('=')?;
            match key {
                "version" => version = Some(value.parse::<u32>().ok()?),
                "sound" => sound = Some(value.parse::<bool>().ok()?),
                "night" => night = Some(value.parse::<bool>().ok()?),
                "alternative_lines" => alternative_lines = value.parse::<bool>().ok()?,
                "volume" => {
                    volume = value.parse::<u8>().ok()?;
                    if volume > 100 {
                        return None;
                    }
                }
                "audio_mode" => {
                    audio_mode = match value {
                        "music" => AudioMode::Music,
                        "minimal" => AudioMode::Minimal,
                        "silent" => AudioMode::Silent,
                        _ => return None,
                    }
                }
                "language" => {
                    user.language = match value {
                        "pt" => Language::Portuguese,
                        "en" => Language::English,
                        _ => return None,
                    }
                }
                "reduced_motion" => user.reduced_motion = value.parse().ok()?,
                "vibration" => user.vibration = value.parse().ok()?,
                "london2" => achievement.london_one_tunnel = value.parse().ok()?,
                "daily" => {
                    if !value.is_empty() {
                        for result in value.split(',') {
                            let (date, score) = result.split_once(':')?;
                            daily.insert(date.parse().ok()?, score.parse().ok()?);
                        }
                    }
                }
                "records" => {
                    let scores = value
                        .split(',')
                        .map(str::parse::<u64>)
                        .collect::<Result<Vec<_>, _>>()
                        .ok()?;
                    // Six slots were written before the city catalogue expanded.
                    if scores.len() != 6 && scores.len() != records.0.len() {
                        return None;
                    }
                    records.0[..scores.len()].copy_from_slice(&scores);
                }
                _ => {}
            }
        }
        (matches!(version, Some(1 | 2))).then_some(Self {
            sound: sound?,
            night: night?,
            alternative_lines,
            records,
            volume,
            audio_mode,
            user,
            achievement,
            daily,
        })
    }
    fn encode(&self) -> String {
        format!(
            "version=2\nsound={}\nnight={}\nalternative_lines={}\nrecords={}\nvolume={}\naudio_mode={}\nlanguage={}\nreduced_motion={}\nvibration={}\nlondon2={}\ndaily={}\n",
            self.sound,
            self.night,
            self.alternative_lines,
            self.records.0.map(|score| score.to_string()).join(","),
            self.volume,
            match self.audio_mode {
                AudioMode::Music => "music",
                AudioMode::Minimal => "minimal",
                AudioMode::Silent => "silent",
            },
            match self.user.language {
                Language::Portuguese => "pt",
                Language::English => "en",
            },
            self.user.reduced_motion,
            self.user.vibration,
            self.achievement.london_one_tunnel,
            self.daily
                .iter()
                .map(|(date, score)| format!("{date}:{score}"))
                .collect::<Vec<_>>()
                .join(",")
        )
    }
}
#[derive(Resource, Default)]
struct Store {
    path: Option<PathBuf>,
    saved: Option<Values>,
    protected: bool,
    reload: Option<Values>,
    retry_at: f64,
    reported: bool,
    record_save_at: f64,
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
            .init_resource::<crate::game::records::AchievementProgress>()
            .init_resource::<UserPreferences>()
            .init_resource::<crate::application::session::daily::DailyChallenge>()
            .init_resource::<crate::application::session::PersistenceRecovery>()
            .insert_resource(Store {
                path: config_path(),
                ..default()
            })
            .add_observer(recover)
            .add_systems(PreStartup, load)
            .add_systems(PostUpdate, save.after(crate::game::records::RecordsUpdate));
    }
}
const RETRY_SECONDS: f64 = 5.;
const RECORD_SAVE_SECONDS: f64 = 1.;

#[derive(SystemParam)]
struct Settings<'w> {
    audio: ResMut<'w, AudioSettings>,
    appearance: ResMut<'w, Appearance>,
    records: ResMut<'w, crate::game::records::Records>,
    user: ResMut<'w, UserPreferences>,
    achievement: ResMut<'w, crate::game::records::AchievementProgress>,
    daily: ResMut<'w, crate::application::session::daily::DailyChallenge>,
}
impl Settings<'_> {
    fn values(&self) -> Values {
        Values {
            sound: self.audio.enabled,
            night: self.appearance.night,
            alternative_lines: self.appearance.alternative_lines,
            records: *self.records,
            volume: (self.audio.gain() * 100.).round() as u8,
            audio_mode: self.audio.mode,
            user: *self.user,
            achievement: *self.achievement,
            daily: self.daily.results.clone(),
        }
    }
    fn apply(&mut self, values: Values, baseline: Option<Values>) {
        // A delayed startup read must preserve settings changed while I/O failed.
        if baseline
            .as_ref()
            .is_none_or(|old| self.audio.enabled == old.sound)
        {
            self.audio.enabled = values.sound;
        }
        if baseline
            .as_ref()
            .is_none_or(|old| self.appearance.night == old.night)
        {
            self.appearance.night = values.night;
        }
        if baseline
            .as_ref()
            .is_none_or(|old| self.appearance.alternative_lines == old.alternative_lines)
        {
            self.appearance.alternative_lines = values.alternative_lines;
        }
        if baseline
            .as_ref()
            .is_none_or(|old| self.audio.gain() == old.volume as f32 / 100.)
        {
            self.audio.volume = values.volume as f32 / 100.;
        }
        if baseline
            .as_ref()
            .is_none_or(|old| self.audio.mode == old.audio_mode)
        {
            self.audio.mode = values.audio_mode;
        }
        if baseline.as_ref().is_none_or(|old| *self.user == old.user) {
            *self.user = values.user;
        }
        self.achievement.london_one_tunnel |= values.achievement.london_one_tunnel;
        for (date, score) in values.daily {
            self.daily.results.insert(date, score);
        }
        for (current, saved) in self.records.0.iter_mut().zip(values.records.0) {
            *current = (*current).max(saved);
        }
    }
}
fn report(store: &mut Store, commands: &mut Commands, now: f64, message: String) {
    store.retry_at = now + RETRY_SECONDS;
    if !store.reported {
        store.reported = true;
        warn!("{message}");
        commands.trigger(crate::application::Notification(message));
    }
}
fn read(store: &mut Store, settings: &mut Settings, commands: &mut Commands, now: f64) {
    let Some(path) = store.path.as_ref() else {
        return;
    };
    match std::fs::read_to_string(path) {
        Ok(text) => {
            if let Some(values) = Values::parse(&text) {
                settings.apply(values.clone(), store.reload.take());
                store.saved = Some(values);
                store.retry_at = 0.;
                store.reported = false;
            } else {
                // Preserve unknown future formats and malformed files for recovery.
                store.protected = true;
                commands.queue(|world: &mut World| {
                    world
                        .resource_mut::<crate::application::session::PersistenceRecovery>()
                        .preferences = true;
                });
                store.reload = None;
                let message = "Formato de preferências desconhecido; arquivo preservado".to_owned();
                warn!("{message}");
                commands.trigger(crate::application::Notification(message));
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            store.reload = None;
            store.retry_at = 0.;
            store.reported = false;
        }
        Err(error) => {
            store.reload.get_or_insert_with(|| settings.values());
            report(
                store,
                commands,
                now,
                format!("Não foi possível ler as preferências; nova tentativa em 5 s: {error}"),
            );
        }
    }
}
fn load(
    mut store: ResMut<Store>,
    mut settings: Settings,
    mut commands: Commands,
    time: Res<Time<Real>>,
) {
    read(
        &mut store,
        &mut settings,
        &mut commands,
        time.elapsed_secs_f64(),
    );
}
fn recover(
    _: On<crate::application::session::RecoverPersistence>,
    mut store: ResMut<Store>,
    mut recovery: ResMut<crate::application::session::PersistenceRecovery>,
    mut commands: Commands,
) {
    if !store.protected && store.reload.is_none() {
        return;
    }
    let Some(path) = store.path.as_ref() else {
        return;
    };
    match crate::platform::persistence::archive_preserving(path) {
        Ok(archive) => {
            store.protected = false;
            store.reload = None;
            store.saved = None;
            store.retry_at = 0.;
            recovery.preferences = false;
            commands.trigger(crate::application::Notification(format!(
                "Preferências anteriores arquivadas em {}",
                archive.display()
            )));
        }
        Err(error) => commands.trigger(crate::application::Notification(format!(
            "Não foi possível arquivar preferências: {error}"
        ))),
    }
}
fn write(path: &std::path::Path, values: &Values) -> std::io::Result<()> {
    std::fs::create_dir_all(path.parent().unwrap())?;
    let temporary = path.with_extension(format!("{}.tmp", std::process::id()));
    let result = std::fs::write(&temporary, values.encode())
        .and_then(|()| std::fs::rename(&temporary, path));
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result
}
fn save(
    mut store: ResMut<Store>,
    mut settings: Settings,
    mut commands: Commands,
    time: Res<Time<Real>>,
    mut exits: MessageReader<AppExit>,
) {
    let now = time.elapsed_secs_f64();
    let exiting = exits.read().next().is_some();
    if store.protected || (!exiting && now < store.retry_at) {
        return;
    }
    if store.reload.is_some() {
        // Read before writing: a transient startup failure must never overwrite old records.
        read(&mut store, &mut settings, &mut commands, now);
        if store.reload.is_some() || store.protected {
            return;
        }
    }
    let values = settings.values();
    if store.saved.as_ref() == Some(&values) {
        return;
    }
    let settings_unchanged = store.saved.as_ref().is_some_and(|saved| {
        saved.sound == values.sound
            && saved.night == values.night
            && saved.alternative_lines == values.alternative_lines
            && saved.volume == values.volume
            && saved.audio_mode == values.audio_mode
            && saved.user == values.user
    });
    if !exiting && settings_unchanged && now < store.record_save_at {
        return;
    }
    let Some(path) = store.path.as_ref() else {
        return;
    };
    match write(path, &values) {
        Ok(()) => {
            store.saved = Some(values);
            store.retry_at = 0.;
            store.reported = false;
            store.record_save_at = now + RECORD_SAVE_SECONDS;
        }
        Err(error) => report(
            &mut store,
            &mut commands,
            now,
            format!(
                "Não foi possível salvar preferências e recordes; nova tentativa em 5 s: {error}"
            ),
        ),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn legacy_records_keep_their_slots_and_new_cities_round_trip() {
        use crate::game::{maps::CityMap, modes::GameMode};
        let mut values =
            Values::parse("version=1\nsound=true\nnight=false\nrecords=10,20,30,40,50,60\n")
                .unwrap();
        assert_eq!(
            values.records.best(CityMap::Paris, GameMode::Extreme),
            Some(60)
        );
        assert_eq!(
            values.records.best(CityMap::Lagos, GameMode::Normal),
            Some(0)
        );
        values.records.submit(CityMap::Lagos, GameMode::Normal, 800);
        assert_eq!(Values::parse(&values.encode()), Some(values));
        assert!(Values::parse("version=1\nsound=true\nnight=false\nrecords=1,2,3\n").is_none());
    }
    use bevy::time::TimeUpdateStrategy;
    use std::time::Duration;
    fn fixture(path: PathBuf) -> App {
        let mut app = App::new();
        app.add_plugins(crate::test_support::minimal_plugins())
            .init_resource::<AudioSettings>()
            .init_resource::<Appearance>()
            .init_resource::<crate::game::records::Records>()
            .init_resource::<crate::game::records::AchievementProgress>()
            .init_resource::<UserPreferences>()
            .init_resource::<crate::application::session::daily::DailyChallenge>()
            .init_resource::<crate::application::session::PersistenceRecovery>()
            .insert_resource(Store {
                path: Some(path),
                ..default()
            })
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs(1)))
            .add_systems(PreStartup, load)
            .add_systems(PostUpdate, save)
            .add_observer(recover);
        app
    }
    fn directory(name: &str) -> PathBuf {
        let directory = std::env::temp_dir().join(format!(
            "minimetro-preferences-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        directory
    }
    fn advance(app: &mut App, seconds: u64) {
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs(
            seconds,
        )));
        app.update();
    }
    #[test]
    fn a_temporary_write_failure_retries_at_intervals_with_the_latest_values() {
        let directory = directory("write-retry");
        let path = directory.join("preferences");
        let mut app = fixture(path.clone());
        app.update();
        std::fs::remove_file(&path).unwrap();
        std::fs::create_dir(&path).unwrap();
        app.world_mut().resource_mut::<AudioSettings>().enabled = false;
        app.update();
        let retry_at = app.world().resource::<Store>().retry_at;
        app.update();
        assert_eq!(app.world().resource::<Store>().retry_at, retry_at);
        std::fs::remove_dir(&path).unwrap();
        app.world_mut().resource_mut::<Appearance>().night = true;
        app.world_mut()
            .resource_mut::<crate::game::records::Records>()
            .0[0] = 123;
        app.update();
        assert!(!path.exists(), "A retry must wait for its deadline");
        advance(&mut app, 5);
        let saved = Values::parse(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert!(!saved.sound);
        assert!(saved.night);
        assert_eq!(saved.records.0[0], 123);
        assert!(!app.world().resource::<Store>().reported);
        std::fs::remove_dir_all(directory).unwrap();
    }
    #[test]
    fn a_delayed_startup_read_merges_existing_records_and_keeps_session_changes() {
        let directory = directory("read-retry");
        let path = directory.join("preferences");
        std::fs::create_dir(&path).unwrap();
        let mut app = fixture(path.clone());
        app.update();
        app.world_mut().resource_mut::<AudioSettings>().enabled = false;
        app.world_mut()
            .resource_mut::<crate::game::records::Records>()
            .0[1] = 456;
        std::fs::remove_dir(&path).unwrap();
        let old = Values {
            volume: 55,
            audio_mode: AudioMode::Music,
            user: default(),
            achievement: default(),
            daily: default(),
            sound: true,
            night: true,
            alternative_lines: true,
            records: {
                let mut records = crate::game::records::Records::default();
                records.0[..2].copy_from_slice(&[123, 100]);
                records
            },
        };
        std::fs::write(&path, old.encode()).unwrap();
        app.update();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), old.encode());
        advance(&mut app, 5);
        let saved = Values::parse(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert!(!saved.sound);
        assert!(saved.night && saved.alternative_lines);
        assert_eq!(&saved.records.0[..2], &[123, 456]);
        std::fs::remove_dir_all(directory).unwrap();
    }
    #[test]
    fn a_delayed_read_never_overwrites_an_incompatible_or_malformed_file() {
        for (name, contents) in [
            ("future-retry", "version=3\nsound=false\nnight=true\n"),
            ("malformed-retry", "version=1\nsound=oops\nnight=true\n"),
        ] {
            let directory = directory(name);
            let path = directory.join("preferences");
            std::fs::create_dir(&path).unwrap();
            let mut app = fixture(path.clone());
            app.update();
            std::fs::remove_dir(&path).unwrap();
            std::fs::write(&path, contents).unwrap();
            advance(&mut app, 5);
            app.world_mut().resource_mut::<Appearance>().night = true;
            advance(&mut app, 100);
            assert_eq!(std::fs::read_to_string(&path).unwrap(), contents);
            assert!(app.world().resource::<Store>().protected);
            std::fs::remove_dir_all(directory).unwrap();
        }
    }
    #[test]
    fn frequent_records_are_coalesced_and_exit_flushes_the_latest_score() {
        let directory = directory("coalesce");
        let path = directory.join("preferences");
        let mut app = fixture(path.clone());
        app.update();
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
            100,
        )));
        for score in 1..=9 {
            app.world_mut()
                .resource_mut::<crate::game::records::Records>()
                .0[0] = score;
            app.update();
            let saved = Values::parse(&std::fs::read_to_string(&path).unwrap()).unwrap();
            assert_eq!(saved.records.0[0], 0);
        }
        app.world_mut()
            .resource_mut::<crate::game::records::Records>()
            .0[0] = 10;
        app.update();
        assert_eq!(
            Values::parse(&std::fs::read_to_string(&path).unwrap())
                .unwrap()
                .records
                .0[0],
            10
        );
        app.world_mut()
            .resource_mut::<crate::game::records::Records>()
            .0[0] = 11;
        app.update();
        assert_eq!(
            Values::parse(&std::fs::read_to_string(&path).unwrap())
                .unwrap()
                .records
                .0[0],
            10
        );
        app.world_mut().write_message(AppExit::Success);
        app.update();
        assert_eq!(
            Values::parse(&std::fs::read_to_string(&path).unwrap())
                .unwrap()
                .records
                .0[0],
            11
        );
        std::fs::remove_dir_all(directory).unwrap();
    }
    #[test]
    fn settings_changes_save_immediately_with_pending_records() {
        let directory = directory("immediate-settings");
        let path = directory.join("preferences");
        let mut app = fixture(path.clone());
        app.update();
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(1)));
        app.world_mut()
            .resource_mut::<crate::game::records::Records>()
            .0[0] = 123;
        app.update();
        assert_eq!(
            Values::parse(&std::fs::read_to_string(&path).unwrap())
                .unwrap()
                .records
                .0[0],
            0
        );
        app.world_mut().resource_mut::<Appearance>().night = true;
        app.update();
        let saved = Values::parse(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert!(saved.night);
        assert_eq!(saved.records.0[0], 123);
        std::fs::remove_dir_all(directory).unwrap();
    }
    #[test]
    fn exit_attempts_pending_io_even_during_the_retry_interval() {
        let directory = directory("exit-retry");
        let path = directory.join("preferences");
        let mut app = fixture(path.clone());
        app.update();
        std::fs::remove_file(&path).unwrap();
        std::fs::create_dir(&path).unwrap();
        app.world_mut().resource_mut::<AudioSettings>().enabled = false;
        app.update();
        std::fs::remove_dir(&path).unwrap();
        app.world_mut().write_message(AppExit::Success);
        app.update();
        assert!(
            !Values::parse(&std::fs::read_to_string(&path).unwrap())
                .unwrap()
                .sound
        );
        std::fs::remove_dir_all(directory).unwrap();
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
        std::fs::write(&path, "version=3\nsound=false\nnight=true\n").unwrap();
        let mut future = fixture(path.clone());
        future.update();
        future.world_mut().resource_mut::<Appearance>().night = true;
        future.update();
        assert!(
            std::fs::read_to_string(path)
                .unwrap()
                .starts_with("version=3")
        );
        std::fs::remove_dir_all(directory).unwrap();
    }
    #[test]
    fn all_options_achievements_and_daily_results_survive_restart() {
        let directory = directory("all-options");
        let path = directory.join("preferences");
        let mut first = fixture(path.clone());
        first.update();
        first.world_mut().resource_mut::<AudioSettings>().volume = 0.2;
        first.world_mut().resource_mut::<AudioSettings>().mode = AudioMode::Minimal;
        *first.world_mut().resource_mut::<UserPreferences>() = UserPreferences {
            language: Language::English,
            reduced_motion: true,
            vibration: true,
        };
        first
            .world_mut()
            .resource_mut::<crate::game::records::AchievementProgress>()
            .london_one_tunnel = true;
        first
            .world_mut()
            .resource_mut::<crate::application::session::daily::DailyChallenge>()
            .submit(20771, 123);
        first.update();
        let mut second = fixture(path);
        second.update();
        assert_eq!(second.world().resource::<AudioSettings>().gain(), 0.2);
        assert_eq!(
            second.world().resource::<AudioSettings>().mode,
            AudioMode::Minimal
        );
        assert!(second.world().resource::<UserPreferences>().reduced_motion);
        assert_eq!(
            second.world().resource::<UserPreferences>().language,
            Language::English
        );
        assert!(
            second
                .world()
                .resource::<crate::game::records::AchievementProgress>()
                .london_one_tunnel
        );
        assert_eq!(
            second
                .world()
                .resource::<crate::application::session::daily::DailyChallenge>()
                .results[&20771],
            123
        );
        second
            .world_mut()
            .resource_mut::<crate::application::session::daily::DailyChallenge>()
            .submit(20771, 999);
        second.update();
        assert_eq!(
            second
                .world()
                .resource::<crate::application::session::daily::DailyChallenge>()
                .results[&20771],
            123
        );
        std::fs::remove_dir_all(directory).unwrap();
    }
    #[test]
    fn explicit_recovery_archives_invalid_preferences_before_new_settings_are_written() {
        let directory = directory("recover");
        let path = directory.join("preferences");
        std::fs::write(&path, "unrecognized bytes").unwrap();
        let mut app = fixture(path.clone());
        app.update();
        assert!(app.world().resource::<Store>().protected);
        app.world_mut()
            .trigger(crate::application::session::RecoverPersistence);
        app.update();
        assert!(!app.world().resource::<Store>().protected);
        let archive = std::fs::read_dir(&directory)
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.path())
            .find(|p| p != &path)
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(archive).unwrap(),
            "unrecognized bytes"
        );
        assert!(Values::parse(&std::fs::read_to_string(path).unwrap()).is_some());
        std::fs::remove_dir_all(directory).unwrap();
    }
    #[test]
    fn invalid_settings_never_partially_apply() {
        assert!(Values::parse("version=1\nsound=false\nnight=oops\n").is_none());
        assert!(Values::parse("version=1\nsound=false\n").is_none());
        for sound in [true, false] {
            for night in [true, false] {
                let values = Values {
                    volume: 55,
                    audio_mode: AudioMode::Music,
                    user: default(),
                    achievement: default(),
                    daily: default(),
                    sound,
                    night,
                    alternative_lines: false,
                    records: default(),
                };
                assert_eq!(Values::parse(&values.encode()), Some(values));
            }
        }
    }

    #[test]
    #[ignore = "manual preference I/O timing"]
    fn measure_record_update_io() {
        use std::time::Instant;
        for increasing_score in [false, true] {
            let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("target")
                .join(format!(
                    "preferences-bench-{}-{increasing_score}",
                    std::process::id()
                ));
            std::fs::create_dir_all(&directory).unwrap();
            let mut app = fixture(directory.join("preferences"));
            app.update();
            app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
                1. / 60.,
            )));
            let mut writes = 0;
            let mut previous = app.world().resource::<Store>().saved.clone();
            let mut times = Vec::new();
            for score in 1..=600 {
                if increasing_score {
                    app.world_mut()
                        .resource_mut::<crate::game::records::Records>()
                        .0[0] = score;
                }
                let started = Instant::now();
                app.update();
                times.push(started.elapsed().as_nanos());
                let saved = app.world().resource::<Store>().saved.clone();
                if saved != previous {
                    writes += 1;
                    previous = saved;
                }
            }
            let total = times.iter().sum::<u128>();
            times.sort_unstable();
            eprintln!(
                "increasing_score={increasing_score}: writes={writes}/600, total={:.2} ms, p50={:.2} us, p95={:.2} us, p99={:.2} us",
                total as f64 / 1e6,
                times[300] as f64 / 1e3,
                times[570] as f64 / 1e3,
                times[594] as f64 / 1e3
            );
            std::fs::remove_dir_all(directory).unwrap();
        }
    }
}

//! Play through the desktop audio adapter and measure its mute and pause intervals.
use bevy::prelude::*;
use mini_metro::{
    application::{
        audio::{AudioCue, AudioTelemetry, InteractionCue},
        session::SessionAction,
    },
    platform::audio::AudioPlaybackPlugin,
    presentation::audio::AudioScorePlugin,
};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

fn listen(app: &mut App, phase: &str, with_cues: bool) {
    println!(
        "AUDIO_PHASE {phase} {}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs_f64()
    );
    let end = Instant::now() + Duration::from_secs(1);
    while Instant::now() < end {
        if with_cues {
            app.world_mut()
                .write_message(InteractionCue(AudioCue::Train(0)));
        }
        app.update();
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn act(app: &mut App, action: SessionAction) {
    app.world_mut().write_message(action);
    app.update();
    app.update();
}

pub fn scenario_main() {
    let mut app = mini_metro::build_seeded_headless_app(42);
    app.add_plugins((AudioScorePlugin, AudioPlaybackPlugin));
    app.update();
    let has_device = app.world().resource::<AudioTelemetry>().device_available;
    assert!(
        has_device || std::env::var_os("MINIMETRO_DISABLE_AUDIO").is_some(),
        "Audio output unavailable"
    );
    act(&mut app, SessionAction::NewGame);
    listen(&mut app, "playing", true);
    let playing = app.world().resource::<AudioTelemetry>().submitted;
    assert!(!has_device || playing > 0);
    act(&mut app, SessionAction::ToggleAudio);
    listen(&mut app, "muted", true);
    assert_eq!(app.world().resource::<AudioTelemetry>().submitted, playing);
    act(&mut app, SessionAction::ToggleAudio);
    listen(&mut app, "unmute", true);
    assert!(!has_device || app.world().resource::<AudioTelemetry>().submitted > playing);
    act(&mut app, SessionAction::Pause);
    listen(&mut app, "paused", false);
    assert_eq!(app.world().resource::<AudioTelemetry>().active_voices, 0);
    act(&mut app, SessionAction::Resume);
    listen(&mut app, "resumed", true);
}

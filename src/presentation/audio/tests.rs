//! Audio decisions are tested without opening a physical playback device.
use super::*;
use crate::{
    application::session::{SessionAction, SessionPlugin},
    game::{
        fleet::FleetPlugin,
        passengers::{PassengerDemand, PassengersPlugin},
        progression::{ProgressionPlugin, Upgrade, WeeklyProgress},
        simulation::SimulationPlugin,
        state::GameStatePlugin,
        stations::{CityGenerator, Shape, Station},
        terrain::Terrain,
    },
    platform::audio::{Output, play},
};

use bevy::{state::app::StatesPlugin, time::TimeUpdateStrategy};
use std::time::Duration;
fn fixture() -> (App, Entity, Entity) {
    let mut app = App::new();
    app.add_plugins((
        crate::test_support::minimal_plugins(),
        StatesPlugin,
        bevy::input::InputPlugin,
        GameStatePlugin,
        SimulationPlugin,
        PassengersPlugin,
        SessionPlugin,
        FleetPlugin,
        ProgressionPlugin,
        AudioScorePlugin,
    ))
    .init_resource::<Network>()
    .add_plugins((
        crate::presentation::interaction::InteractionPlugin,
        crate::presentation::keyboard::KeyboardActionsPlugin,
    ))
    .init_resource::<CityGenerator>()
    .init_resource::<Terrain>()
    .insert_state(GameState::Playing)
    .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
        1. / 60.,
    )));
    app.world_mut().resource_mut::<PassengerDemand>().enabled = false;
    let origin = app
        .world_mut()
        .spawn(Station {
            shape: Shape::Circle,
            position: Vec2::ZERO,
        })
        .id();
    let destination = app
        .world_mut()
        .spawn(Station {
            shape: Shape::Square,
            position: Vec2::new(130., 0.),
        })
        .id();
    app.world_mut().resource_mut::<Network>().lines[0].stops = vec![origin, destination];
    app.update();
    (app, origin, destination)
}
#[test]
fn score_responds_to_station_growth_delivery_and_real_train_arrivals() {
    let (mut app, _, _) = fixture();
    let mut heard_train = false;
    for _ in 0..12 {
        app.update();
        heard_train |= app
            .world()
            .resource::<SoundQueue>()
            .cues
            .contains(&AudioCue::Train(0));
    }
    assert!(heard_train);

    app.world_mut().spawn(Station {
        shape: Shape::Star,
        position: Vec2::new(260., 0.),
    });
    app.world_mut().resource_mut::<PassengerStats>().delivered += 1;
    app.world_mut().write_message(PassengerServiceEvent {
        train: Entity::PLACEHOLDER,
        station: Entity::PLACEHOLDER,
        passenger: crate::game::passengers::Passenger::new(Shape::Circle),
        kind: PassengerEventKind::Delivered,
        line: 1,
        at: 0.,
    });
    app.update();
    let cues = &app.world().resource::<SoundQueue>().cues;
    assert!(cues.contains(&AudioCue::Station(Shape::Star)));
    assert!(cues.contains(&AudioCue::Delivery(1)));
    app.update();
    assert!(
        !app.world()
            .resource::<SoundQueue>()
            .cues
            .iter()
            .any(|cue| matches!(cue, AudioCue::Delivery(_)))
    );
}
#[test]
fn mute_and_pause_consume_events_without_replaying_a_backlog() {
    let (mut app, _, _) = fixture();
    app.world_mut().resource_mut::<AudioSettings>().enabled = false;
    app.world_mut().resource_mut::<PassengerStats>().delivered += 10;
    app.update();
    assert!(app.world().resource::<SoundQueue>().cues.is_empty());
    assert!(app.world().resource::<SoundQueue>().reset);
    app.world_mut().resource_mut::<AudioSettings>().enabled = true;
    app.update();
    assert!(
        !app.world()
            .resource::<SoundQueue>()
            .cues
            .iter()
            .any(|cue| matches!(cue, AudioCue::Delivery(_)))
    );
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Paused);
    app.update();
    assert!(app.world().resource::<SoundQueue>().cues.is_empty());
    assert!(app.world().resource::<SoundQueue>().reset);
    for _ in 0..90 {
        app.update();
        assert!(app.world().resource::<SoundQueue>().cues.is_empty());
    }
}
#[test]
fn transition_chords_play_once_and_mute_works_during_a_weekly_modal() {
    let (mut app, _, _) = fixture();
    app.world_mut().resource_mut::<WeeklyProgress>().offers =
        Some([Upgrade::Carriage, Upgrade::Tunnels]);
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::Upgrade);
    app.update();
    assert_eq!(
        app.world().resource::<SoundQueue>().cues,
        vec![AudioCue::Upgrade]
    );
    app.update();
    assert!(app.world().resource::<SoundQueue>().cues.is_empty());
    app.world_mut().write_message(SessionAction::ToggleAudio);
    app.update();
    assert!(!app.world().resource::<AudioSettings>().enabled);
    assert!(app.world().resource::<WeeklyProgress>().offers.is_some());
    app.world_mut()
        .resource_mut::<NextState<GameState>>()
        .set(GameState::GameOver);
    app.update();
    assert!(app.world().resource::<SoundQueue>().cues.is_empty());
}
#[test]
fn restart_clears_sound_tails_and_keeps_the_mute_preference() {
    let (mut app, _, _) = fixture();
    app.world_mut().resource_mut::<AudioSettings>().enabled = false;
    app.world_mut().resource_mut::<GameClock>().elapsed = 10.;
    app.update();
    app.world_mut().write_message(SessionAction::NewGame);
    app.update();
    assert!(app.world().resource::<SoundQueue>().reset);
    assert!(!app.world().resource::<AudioSettings>().enabled);
    assert!(app.world().resource::<SoundQueue>().cues.is_empty());
}

#[test]
fn missing_output_device_keeps_the_game_and_score_running() {
    let (mut app, _, _) = fixture();
    app.world_mut().insert_non_send(Output {
        voices: Vec::new(),
        bank: HashMap::new(),
        device: None,
    });
    app.add_systems(PostUpdate, play.after(AudioScoreSet));
    app.world_mut().resource_mut::<PassengerStats>().delivered += 1;
    app.update();
    assert!(!app.world().resource::<AudioTelemetry>().device_available);
    assert_eq!(app.world().resource::<AudioTelemetry>().active_voices, 0);
    assert_eq!(
        *app.world().resource::<State<GameState>>().get(),
        GameState::Playing
    );
}

#[test]
fn master_gain_rejects_nonfinite_values_and_stays_in_range() {
    for volume in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            AudioSettings {
                enabled: true,
                volume,
                ..default()
            }
            .gain(),
            0.
        );
    }
    assert_eq!(
        AudioSettings {
            enabled: true,
            volume: 2.,
            ..default()
        }
        .gain(),
        1.
    );
    assert_eq!(
        AudioSettings {
            enabled: true,
            volume: -1.,
            ..default()
        }
        .gain(),
        0.
    );
}

use std::collections::HashMap;

#[test]
fn three_individual_delivery_events_remain_three_cues_in_the_same_render_frame() {
    let (mut app, _, _) = fixture();
    app.update();
    for n in 0..3 {
        app.world_mut().write_message(PassengerServiceEvent {
            train: Entity::PLACEHOLDER,
            station: Entity::PLACEHOLDER,
            passenger: crate::game::passengers::Passenger::new(Shape::Circle),
            kind: PassengerEventKind::Delivered,
            line: 0,
            at: n as f64 * 25. / 60.,
        });
    }
    app.update();
    assert_eq!(
        app.world()
            .resource::<SoundQueue>()
            .cues
            .iter()
            .filter(|cue| matches!(cue, AudioCue::Delivery(0)))
            .count(),
        3
    );
    app.update();
    assert!(
        !app.world()
            .resource::<SoundQueue>()
            .cues
            .iter()
            .any(|cue| matches!(cue, AudioCue::Delivery(_)))
    );
}

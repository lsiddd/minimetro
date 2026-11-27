use super::*;
use crate::application::media::{MAX_FRAMES, encode};

fn recording_app() -> App {
    let mut app = crate::build_headless_app();
    app.add_plugins(crate::presentation::interaction::InteractionPlugin)
        .init_resource::<Photo>()
        .init_resource::<Assets<Image>>()
        .add_plugins(TimelapsePlugin);
    app
}

fn assert_exit_skips_ready_readback(app: &mut App) {
    app.world_mut().resource_mut::<Timelapse>().capture = Some(Capture {
        id: 1,
        elapsed: 0.,
        started: 0.,
        final_frame: false,
        warmup: 1,
    });
    app.update();
    assert!(matches!(
        app.should_exit(),
        Some(bevy::app::AppExit::Success)
    ));
    let world = app.world_mut();
    assert_eq!(world.query::<&Screenshot>().iter(world).count(), 0);
}

#[test]
fn exiting_does_not_submit_a_new_gpu_readback() {
    let mut app = recording_app();
    app.update();
    app.world_mut().write_message(bevy::app::AppExit::Success);
    assert_exit_skips_ready_readback(&mut app);
}

#[test]
fn closing_the_window_skips_a_readback_due_on_the_exit_frame() {
    use bevy::window::{PrimaryWindow, WindowCloseRequested};

    let mut app = recording_app();
    app.add_plugins(WindowPlugin::default());
    app.update();
    let world = app.world_mut();
    let window = world
        .query_filtered::<Entity, With<PrimaryWindow>>()
        .single(world)
        .unwrap();
    world.write_message(WindowCloseRequested { window });
    app.update();
    assert!(app.should_exit().is_none());
    assert_exit_skips_ready_readback(&mut app);
}

#[test]
fn a_rejected_export_is_not_replayed_when_the_modal_closes_in_the_same_batch() {
    let mut app = recording_app();
    app.update();
    app.world_mut().write_message(SessionAction::NewGame);
    app.update();
    app.update();
    for action in [
        SessionAction::OpenGuide,
        SessionAction::ExportTimelapse,
        SessionAction::CloseGuide,
    ] {
        app.world_mut().write_message(action);
    }
    app.update();
    assert!(!app.world().resource::<Timelapse>().is_exporting());
    assert!(app.world().resource::<Photo>().notice.is_none());
}

#[test]
fn saved_history_keeps_pixels_elapsed_times_and_future_capture_cadence() {
    let mut history = History::default();
    for (elapsed, color) in [(0.5, 0), (12.5, 1), (24.5, 0)] {
        history.push(Sample {
            elapsed,
            frame: Arc::new(gif::Frame::from_palette_pixels(
                WIDTH,
                HEIGHT,
                vec![color; WIDTH as usize * HEIGHT as usize],
                vec![255, 255, 255, 255, 0, 0],
                None,
            )),
        });
    }
    let text = ron::to_string(&history).unwrap();
    let restored: History = ron::from_str(&text).unwrap();
    assert_eq!(restored.interval, history.interval);
    assert_eq!(restored.next_at, history.next_at);
    for (a, b) in history.samples.iter().zip(&restored.samples) {
        assert_eq!(a.elapsed, b.elapsed);
        assert_eq!(a.frame.buffer, b.frame.buffer);
        assert_eq!(a.frame.palette, b.frame.palette);
    }
    assert_eq!(restored.samples.len(), 3);
    let broken = text.replace(&format!("next_at:{}", history.next_at), "next_at:NaN");
    assert_ne!(broken, text);
    assert!(ron::from_str::<History>(&broken).is_err());
}
fn sample(elapsed: f64, color: u8) -> Sample {
    Sample {
        elapsed,
        frame: Arc::new(gif::Frame::from_palette_pixels(
            2,
            2,
            vec![color; 4],
            vec![255, 255, 255, 255, 0, 0],
            None,
        )),
    }
}
#[test]
fn long_histories_remain_bounded_and_keep_the_first_and_latest_maps_in_order() {
    let mut history = History::default();
    for index in 0..1000 {
        history.push(sample(index as f64 * 12., (index % 2) as u8));
        assert!(history.samples.len() <= MAX_FRAMES);
        assert_eq!(history.samples.first().unwrap().elapsed, 0.);
        assert_eq!(history.samples.last().unwrap().elapsed, index as f64 * 12.);
        assert!(
            history
                .samples
                .windows(2)
                .all(|pair| pair[0].elapsed < pair[1].elapsed)
        );
    }
    assert!(history.interval > crate::game::state::DAY_SECONDS);
    assert_eq!(
        history.next_at,
        history.samples.last().unwrap().elapsed + history.interval
    );
}
#[test]
fn exported_gif_decodes_with_complete_frames_delays_and_an_infinite_loop() {
    let samples = [sample(0., 0), sample(12., 1), sample(24., 0)];
    let mut bytes = Vec::new();
    encode(&mut bytes, &samples).unwrap();
    let mut options = gif::DecodeOptions::new();
    options.set_color_output(gif::ColorOutput::RGBA);
    let mut decoder = options.read_info(std::io::Cursor::new(bytes)).unwrap();
    assert_eq!((decoder.width(), decoder.height()), (2, 2));
    for (color, delay) in [
        ([255, 255, 255, 255], 100),
        ([255, 0, 0, 255], 35),
        ([255, 255, 255, 255], 200),
    ] {
        let frame = decoder.read_next_frame().unwrap().unwrap();
        assert_eq!(frame.delay, delay);
        assert_eq!(frame.buffer.as_ref(), color.repeat(4));
    }
    assert!(decoder.read_next_frame().unwrap().is_none());
    assert_eq!(decoder.repeat(), gif::Repeat::Infinite);
}
#[test]
fn loading_a_headless_save_clears_the_previous_map_recording() {
    use crate::platform::persistence::{load_session, save_session};
    let path = std::env::temp_dir().join(format!(
        "minimetro-media-restore-{}.ron",
        std::process::id()
    ));
    let mut app = crate::build_seeded_headless_app(42);
    app.update();
    save_session(app.world_mut(), &path).unwrap();
    app.init_resource::<Timelapse>()
        .add_observer(restore_history);
    let world = app.world_mut();
    world
        .resource_mut::<Timelapse>()
        .history
        .push(sample(12., 0));
    assert!(load_session(world, &path).unwrap());
    assert_eq!(world.resource::<Timelapse>().frame_count(), 0);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn restart_discards_pending_capture_and_history_without_reusing_callback_ids() {
    let mut recording = Timelapse::default();
    recording.history.push(sample(12., 0));
    recording.capture = Some(Capture {
        id: 4,
        elapsed: 13.,
        warmup: 0,
        started: 0.,
        final_frame: true,
    });
    recording.serial = 4;
    recording.requested = true;
    recording.last_path = Some(PathBuf::from("previous.gif"));
    recording.reset();
    assert_eq!(recording.frame_count(), 0);
    assert!(!recording.is_exporting());
    assert!(recording.capture.is_none());
    assert_ne!(recording.serial, 4);
    assert_eq!(recording.history.next_at, 0.5);
    assert_eq!(recording.last_path, Some(PathBuf::from("previous.gif")));
}
#[test]
fn failed_writes_remove_only_their_own_partial_file_and_leave_history_available() {
    let root = std::env::temp_dir().join(format!("minimetro-gif-test-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let destination = root.join("invalid.gif");
    assert!(write_file(&destination, &[]).is_err());
    assert!(!destination.exists());
    assert!(!destination.with_extension("gif.part").exists());
    let samples = [sample(0., 1)];
    let temporary = destination.with_extension("gif.part");
    std::fs::write(&temporary, b"unrelated file").unwrap();
    assert!(write_file(&destination, &samples).is_err());
    assert_eq!(std::fs::read(&temporary).unwrap(), b"unrelated file");
    std::fs::remove_file(&temporary).unwrap();
    write_file(&destination, &samples).unwrap();
    assert!(destination.exists());
    assert_eq!(samples.len(), 1);
    std::fs::remove_dir_all(root).unwrap();
}

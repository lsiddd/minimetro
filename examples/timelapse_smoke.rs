//! Actual offscreen GPU frames, native GIF export, decoding and clean restart.
#[path = "support/artifacts.rs"]
mod artifacts;
use bevy::{
    asset::RenderAssetUsages,
    input::InputSystems,
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
    time::TimeUpdateStrategy,
};
use mini_metro::{
    application::{
        media::{HEIGHT, WIDTH},
        session::SessionAction,
        settings::{Appearance, AudioSettings},
    },
    game::{
        network::Network,
        passengers::PassengerDemand,
        state::{GameClock, GameState, SessionStatus},
        stations::Station,
        terrain::Terrain,
    },
    presentation::{photo::Photo, scene::MapCamera, timelapse::Timelapse},
};
#[derive(Resource, Default)]
struct Scenario {
    frame: usize,
    stage: usize,
    stations: Vec<Entity>,
    frozen: f32,
    finished_at: usize,
    history_count: usize,
}
fn main() {
    assert!(
        std::env::var_os("MINIMETRO_PHOTO_DIR").is_some(),
        "Use an isolated export directory"
    );
    mini_metro::build_app()
        .insert_state(GameState::Playing)
        .insert_resource(SessionStatus { started: true })
        .insert_resource(AudioSettings {
            enabled: false,
            ..default()
        })
        .insert_resource(TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_millis(50),
        ))
        .init_resource::<Scenario>()
        .add_systems(PreUpdate, drive.after(InputSystems))
        .run();
}
fn verify(path: &std::path::Path) {
    let mut options = gif::DecodeOptions::new();
    options.set_color_output(gif::ColorOutput::RGBA);
    let mut decoder = options
        .read_info(std::fs::File::open(path).unwrap())
        .unwrap();
    assert_eq!((decoder.width(), decoder.height()), (WIDTH, HEIGHT));
    let mut frames = Vec::new();
    while let Some(frame) = decoder.read_next_frame().unwrap() {
        frames.push(frame.buffer.to_vec());
    }
    assert!(
        frames.len() >= 4,
        "Expected the historical maps and a final frame"
    );
    assert_eq!(decoder.repeat(), gif::Repeat::Infinite);
    for (index, pixels) in frames.iter().enumerate() {
        let background = &pixels[..4];
        for y in [15usize, 25, 370, 380] {
            for x in (10..630).step_by(5) {
                let offset = (y * WIDTH as usize + x) * 4;
                assert!(
                    pixels[offset..offset + 3]
                        .iter()
                        .zip(background)
                        .all(|(a, b)| a.abs_diff(*b) < 8),
                    "HUD leaked into frame {index} at {x},{y}"
                );
            }
        }
    }
    assert!(
        frames[0][0] > 220,
        "First snapshot should retain its day theme"
    );
    assert!(
        frames.last().unwrap()[0] < 70,
        "Last snapshot should retain its night theme"
    );
    assert_ne!(frames[0], frames[1], "Network changes were not recorded");
    let rail = (160 * WIDTH as usize + 265) * 4;
    assert!(
        frames[0][rail] > 200 && frames[0][rail + 1] < 100 && frames[0][rail + 2] < 100,
        "The first map lost its committed red track"
    );
    for (pixels, path) in [
        (&frames[0], "/tmp/mini-metro-timelapse-first.png"),
        (frames.last().unwrap(), "/tmp/mini-metro-timelapse-last.png"),
    ] {
        Image::new(
            Extent3d {
                width: WIDTH.into(),
                height: HEIGHT.into(),
                ..default()
            },
            TextureDimension::D2,
            pixels.clone(),
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::default(),
        )
        .try_into_dynamic()
        .unwrap()
        .save(artifacts::path(path))
        .unwrap();
    }
    println!(
        "GIF_EXPORT {} ({} map-only frames)",
        path.display(),
        frames.len()
    );
}
fn click_export(world: &mut World) {
    let point = world
        .query::<(
            &mini_metro::presentation::interaction::UiButton,
            &GlobalTransform,
        )>()
        .iter(world)
        .find(|(button, _)| button.action == SessionAction::ExportTimelapse)
        .unwrap()
        .1
        .translation();
    let (camera, transform) = world
        .query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>()
        .single(world)
        .unwrap();
    let cursor = camera.world_to_viewport(transform, point).unwrap();
    let mut windows = world.query::<&mut Window>();
    let mut window = windows.single_mut(world).unwrap();
    let window = window.bypass_change_detection();
    window.focused = true;
    window.set_cursor_position(Some(cursor));
    world
        .resource_mut::<ButtonInput<MouseButton>>()
        .press(MouseButton::Left);
}
fn drive(world: &mut World) {
    world.resource_mut::<Scenario>().frame += 1;
    let frame = world.resource::<Scenario>().frame;
    let keyboard = std::env::args().any(|arg| arg == "--keyboard");
    assert!(
        frame < 2000,
        "Timelapse smoke timed out at stage {}",
        world.resource::<Scenario>().stage
    );
    if frame == 5 {
        world.resource_mut::<PassengerDemand>().enabled = false;
        *world.resource_mut::<Terrain>() = default();
        let old = world
            .query_filtered::<Entity, With<Station>>()
            .iter(world)
            .collect::<Vec<_>>();
        for entity in old {
            world.despawn(entity);
        }
        let stations = [
            (
                mini_metro::game::stations::Shape::Circle,
                Vec2::new(-220., 80.),
            ),
            (
                mini_metro::game::stations::Shape::Square,
                Vec2::new(0., 80.),
            ),
        ]
        .map(|(shape, position)| world.spawn(Station { shape, position }).id())
        .to_vec();
        world.resource_mut::<Network>().lines[0].stops = stations.clone();
        world.resource_mut::<Scenario>().stations = stations;
    }
    match world.resource::<Scenario>().stage {
        0 if world.resource::<Timelapse>().frame_count() >= 1 && frame > 30 => {
            let station = world
                .spawn(Station {
                    shape: mini_metro::game::stations::Shape::Triangle,
                    position: Vec2::new(220., -100.),
                })
                .id();
            world.resource_mut::<Scenario>().stations.push(station);
            world.resource_mut::<Network>().lines[0].stops.push(station);
            world.resource_mut::<GameClock>().elapsed = 13.;
            world.resource_mut::<Scenario>().stage = 1;
        }
        1 if world.resource::<Timelapse>().frame_count() >= 2 => {
            world.resource_mut::<Appearance>().night = true;
            let station = world
                .spawn(Station {
                    shape: mini_metro::game::stations::Shape::Star,
                    position: Vec2::new(-200., -120.),
                })
                .id();
            let circle = world.resource::<Scenario>().stations[0];
            world.resource_mut::<Network>().lines[1].stops = vec![circle, station];
            world.resource_mut::<GameClock>().elapsed = 26.;
            world.resource_mut::<Scenario>().stage = 2;
        }
        2 if world.resource::<Timelapse>().frame_count() >= 3 => {
            if !keyboard {
                world.write_message(SessionAction::Pause);
            }
            world.resource_mut::<Scenario>().stage = 3;
        }
        3 if keyboard || *world.resource::<State<GameState>>().get() == GameState::Paused => {
            // Wait until the new pause controls have been built and transformed.
            if !keyboard
                && !world
                    .query::<&mini_metro::presentation::interaction::UiButton>()
                    .iter(world)
                    .any(|button| button.action == SessionAction::ExportTimelapse)
            {
                return;
            }
            world.resource_mut::<Scenario>().frozen = world.resource::<GameClock>().elapsed;
            world.resource_mut::<Scenario>().history_count =
                world.resource::<Timelapse>().frame_count();
            if keyboard {
                world
                    .resource_mut::<ButtonInput<KeyCode>>()
                    .press(KeyCode::F11);
            } else {
                click_export(world);
            }
            world.resource_mut::<Scenario>().stage = 4;
        }
        4 => {
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .release(MouseButton::Left);
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::F11);
            if keyboard {
                assert!(
                    world.resource::<GameClock>().elapsed > world.resource::<Scenario>().frozen
                );
            } else {
                assert_eq!(
                    world.resource::<GameClock>().elapsed,
                    world.resource::<Scenario>().frozen
                );
            }
            assert_eq!(
                *world.resource::<State<GameState>>().get(),
                if keyboard {
                    GameState::Playing
                } else {
                    GameState::Paused
                }
            );
            let failed = world
                .resource::<Photo>()
                .notice
                .as_ref()
                .is_some_and(|message| message.starts_with("Falha ao salvar animação:"));
            if std::env::args().any(|arg| arg == "--expect-failure") && failed {
                assert!(world.resource::<Timelapse>().last_path.is_none());
                assert!(world.resource::<Timelapse>().frame_count() >= 3);
                assert!(!world.resource::<Timelapse>().is_exporting());
                println!(
                    "Verified failed GIF export preserves the paused session and recorded history"
                );
                world.write_message(bevy::app::AppExit::Success);
            } else if let Some(path) = world.resource::<Timelapse>().last_path.clone() {
                assert_eq!(
                    world.resource::<Timelapse>().frame_count(),
                    world.resource::<Scenario>().history_count,
                    "Export must not alter the automatic recording cadence"
                );
                verify(&path);
                world.write_message(SessionAction::NewGame);
                world.resource_mut::<Scenario>().finished_at = frame;
                world.resource_mut::<Scenario>().stage = 5;
            }
        }
        5 if frame >= world.resource::<Scenario>().finished_at + 3 => {
            assert_eq!(world.resource::<Timelapse>().frame_count(), 0);
            assert_eq!(
                *world.resource::<State<GameState>>().get(),
                GameState::Playing
            );
            println!(
                "Verified GPU recording, network changes, GIF decoding, day/night, hidden HUD, export through button/F11, preserved play/pause and clean restart"
            );
            world.write_message(bevy::app::AppExit::Success);
        }
        _ => {}
    }
}

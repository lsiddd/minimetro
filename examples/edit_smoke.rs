//! Exercises the actual window-to-world input path and captures the resulting map.
#[path = "support/artifacts.rs"]
mod artifacts;
use bevy::{
    app::AppExit,
    input::InputSystems,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured, save_to_disk},
    window::PrimaryWindow,
};
use mini_metro::{
    game::{
        network::Network,
        stations::{CityGenerator, Station},
    },
    presentation::scene::MapCamera,
};

fn main() {
    mini_metro::build_app()
        .insert_state(mini_metro::game::state::GameState::Playing)
        .insert_resource(CityGenerator::seeded(42))
        .add_systems(PreUpdate, drive_pointer.after(InputSystems))
        .run();
}

fn drive_pointer(
    mut frames: Local<u32>,
    mut window: Single<&mut Window, With<PrimaryWindow>>,
    camera: Single<(&Camera, &GlobalTransform), With<MapCamera>>,
    stations: Query<(Entity, &Station)>,
    mut mouse: ResMut<ButtonInput<MouseButton>>,
    network: Res<Network>,
    mut commands: Commands,
) {
    *frames += 1;
    let mut stations: Vec<_> = stations.iter().collect();
    stations.sort_by_key(|(e, _)| e.to_bits());
    if (10..=12).contains(&*frames) {
        let (_, station) = stations[(*frames - 10) as usize];
        let (camera, transform) = *camera;
        let p = camera
            .world_to_viewport(transform, station.position.extend(0.0))
            .expect("Project station");
        // Inject logical input without requesting an OS cursor warp (unsupported on Wayland).
        let window = window.bypass_change_detection();
        window.focused = true;
        window.set_cursor_position(Some(p));
        if *frames == 10 {
            mouse.press(MouseButton::Left);
        }
    }
    if *frames == 13 {
        mouse.release(MouseButton::Left);
    }
    if *frames == 40 {
        assert_eq!(
            network.lines[0].stops,
            stations.iter().map(|(e, _)| *e).collect::<Vec<_>>()
        );
        commands
            .spawn(Screenshot::primary_window())
            .observe(save_to_disk(artifacts::path("/tmp/mini-metro-stage2.png")))
            .observe(verify_map);
    }
    assert!(*frames < 3000, "Input smoke test timed out");
}

fn verify_map(capture: On<ScreenshotCaptured>, mut exit: MessageWriter<AppExit>) {
    let image = &capture.image;
    let mut route_pixels = 0;
    let mut station_pixels = 0;
    for y in 0..image.height() {
        for x in 0..image.width() {
            let color = image.get_color_at(x, y).unwrap().to_srgba();
            if color.red > 0.7 && color.green < 0.4 && color.blue < 0.4 {
                route_pixels += 1;
            }
            if color.red < 0.3 && color.green < 0.3 && color.blue < 0.3 {
                station_pixels += 1;
            }
        }
    }
    assert!(
        route_pixels > 1000,
        "Expected a visible red route, got {route_pixels}"
    );
    assert!(station_pixels > 100, "Expected station outlines");
    println!(
        "Verified three-stop drag through actual input; map has {route_pixels} route pixels and {station_pixels} outline pixels"
    );
    exit.write(AppExit::Success);
}

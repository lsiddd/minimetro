//! Exercises the actual window-to-world input path and captures the resulting map.
#[path = "support/artifacts.rs"]
mod artifacts;
#[macro_use]
#[path = "support/scenario.rs"]
mod scenario;
use bevy::{
    app::AppExit,
    ecs::system::SystemParam,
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

#[derive(SystemParam)]
struct View<'w, 's> {
    window: Single<'w, 's, &'static mut Window, With<PrimaryWindow>>,
    camera: Single<'w, 's, (&'static Camera, &'static GlobalTransform), With<MapCamera>>,
}

fn main() {
    mini_metro::build_app()
        .add_plugins(scenario::SupportPlugin)
        .insert_state(mini_metro::game::state::GameState::Playing)
        .insert_resource(CityGenerator::seeded(42))
        .add_systems(
            PreUpdate,
            drive_pointer.after(InputSystems).run_if(scenario::ready),
        )
        .run();
}

fn drive_pointer(
    mut flow: ResMut<scenario::Flow>,
    view: View,
    stations: Query<(Entity, &Station)>,
    mut mouse: ResMut<ButtonInput<MouseButton>>,
    model: (
        Res<Network>,
        Res<mini_metro::presentation::input::PointerState>,
    ),
    mut commands: Commands,
) {
    let View { mut window, camera } = view;
    let (network, pointer) = model;
    let stage = flow.step(&[
        "begin route",
        "extend to middle",
        "extend to end",
        "release route",
        "capture committed route",
    ]);
    let mut stations: Vec<_> = stations.iter().collect();
    stations.sort_by_key(|(e, _)| e.to_bits());
    await_equal!(flow, stations.len(), 3);
    let target = match stage {
        "begin route" => Some(0),
        "extend to middle" => {
            await_condition!(flow, pointer.draft.is_some());
            Some(1)
        }
        "extend to end" => {
            await_condition!(
                flow,
                pointer
                    .draft
                    .as_ref()
                    .is_some_and(|d| d.route.stops.len() == 2)
            );
            Some(2)
        }
        "release route" => {
            await_condition!(
                flow,
                pointer
                    .draft
                    .as_ref()
                    .is_some_and(|d| d.route.stops.len() == 3)
            );
            mouse.release(MouseButton::Left);
            None
        }
        "capture committed route" => {
            await_equal!(
                flow,
                network.lines[0].stops,
                stations.iter().map(|(e, _)| *e).collect::<Vec<_>>()
            );
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(artifacts::path("mini-metro-stage2.png")))
                .observe(verify_map);
            None
        }
        _ => return,
    };
    if let Some(index) = target {
        let (camera, transform) = *camera;
        let p = camera
            .world_to_viewport(transform, stations[index].1.position.extend(0.0))
            .expect("Project station");
        let window = window.bypass_change_detection();
        window.focused = true;
        window.set_cursor_position(Some(p));
        if stage == "begin route" {
            mouse.press(MouseButton::Left);
        }
    }
    flow.advance();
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

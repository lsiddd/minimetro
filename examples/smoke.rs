//! Opens a real window, verifies a GPU-rendered frame, then exits.
#[path = "support/artifacts.rs"]
mod artifacts;
#[macro_use]
#[path = "support/scenario.rs"]
mod scenario;
use bevy::{
    app::AppExit,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
};

fn main() {
    mini_metro::build_app()
        .add_plugins(scenario::SupportPlugin)
        .add_systems(Update, capture_once.run_if(scenario::ready))
        .run();
}

fn capture_once(mut commands: Commands, mut flow: ResMut<scenario::Flow>) {
    if flow.step(&["request usable rendered frame", "await pixel verification"])
        == "request usable rendered frame"
    {
        commands
            .spawn(Screenshot::primary_window())
            .observe(bevy::render::view::screenshot::save_to_disk(
                artifacts::path("smoke.png"),
            ))
            .observe(verify_frame);
        flow.advance();
    }
}

fn verify_frame(capture: On<ScreenshotCaptured>, mut exit: MessageWriter<AppExit>) {
    let image = &capture.image;
    assert!(image.width() > 0 && image.height() > 0);
    let pixel = image.get_color_at(0, 0).expect("Readable screenshot");
    let actual = pixel.to_srgba();
    let expected = mini_metro::presentation::config::BACKGROUND.to_srgba();
    for (a, b) in [
        (actual.red, expected.red),
        (actual.green, expected.green),
        (actual.blue, expected.blue),
    ] {
        assert!((a - b).abs() < 0.01, "Unexpected background color");
    }
    println!(
        "Verified rendered window: {} × {}, background correct",
        image.width(),
        image.height()
    );
    exit.write(AppExit::Success);
}

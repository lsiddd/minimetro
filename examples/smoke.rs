//! Check that the home menu exposes Play and renders its transit lines.
use crate::artifacts;
use bevy::{
    app::AppExit,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
};
use mini_metro::{application::session::SessionAction, presentation::interaction::UiButton};

pub fn scenario_main() {
    mini_metro::build_app()
        .add_systems(Update, check_menu)
        .run();
}

fn check_menu(buttons: Query<&UiButton>, captures: Query<&Screenshot>, mut commands: Commands) {
    if !captures.is_empty()
        || !buttons
            .iter()
            .any(|button| button.action == SessionAction::ShowCities)
    {
        return;
    }
    commands.spawn(Screenshot::primary_window()).observe(
        |event: On<ScreenshotCaptured>, mut exit: MessageWriter<AppExit>| {
            let image = &event.image;
            let has_colored_line = (0..20).any(|y| {
                (0..32).any(|x| {
                    let pixel = image
                        .get_color_at(x * (image.width() - 1) / 31, y * (image.height() - 1) / 19)
                        .expect("Readable menu frame")
                        .to_srgba();
                    pixel.red.max(pixel.green).max(pixel.blue)
                        - pixel.red.min(pixel.green).min(pixel.blue)
                        > 0.2
                })
            });
            if has_colored_line {
                artifacts::save(image, "smoke.png");
                exit.write(AppExit::Success);
            }
        },
    );
}

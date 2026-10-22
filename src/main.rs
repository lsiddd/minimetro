//! Desktop entry point. Assembly lives in the library.
fn main() {
    mini_metro::build_app()
        .add_plugins(mini_metro::platform::DesktopPlugin)
        .run();
}

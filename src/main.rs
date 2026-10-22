//! Desktop entry point. Game configuration lives in the library.
fn main() {
    mini_metro::build_app()
        .add_plugins((
            mini_metro::preferences::PreferencesPlugin,
            mini_metro::focus::FocusPausePlugin,
            mini_metro::persistence::SessionPersistencePlugin::default(),
        ))
        .run();
}

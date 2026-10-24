//! An unavailable agent must leave the real graphical game responsive.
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
use mini_metro::{
    application::{agent_runtime::AgentStatus, session::SessionAction},
    game::{
        maps::{CityMap, MapSelection},
        random::SessionSeed,
        state::GameClock,
        stations::CityGenerator,
    },
    platform::agent::{AgentConfig, AgentPlugin},
};

fn main() {
    let socket = std::env::temp_dir().join(format!(
        "minimetro-absent-agent-{}.sock",
        std::process::id()
    ));
    mini_metro::build_app()
        .add_plugins((
            scenario::SupportPlugin,
            AgentPlugin(AgentConfig::at(socket)),
        ))
        .insert_resource(SessionSeed(Some(42)))
        .insert_resource(CityGenerator::seeded(42))
        .insert_resource(MapSelection {
            selected: CityMap::London,
            active: CityMap::London,
        })
        .add_systems(Startup, |mut actions: MessageWriter<SessionAction>| {
            actions.write(SessionAction::NewGame);
        })
        .add_systems(Update, verify.run_if(scenario::ready))
        .run();
}

fn verify(
    clock: Res<GameClock>,
    status: Res<AgentStatus>,
    labels: Query<&Text2d>,
    mut flow: ResMut<scenario::Flow>,
    mut commands: Commands,
) {
    if flow.step(&[
        "running game and visible agent status",
        "await agent screenshot",
    ]) != "running game and visible agent status"
    {
        return;
    }
    await_condition!(flow, clock.elapsed >= 2.);
    await_condition!(
        flow,
        labels.iter().any(|text| text.0.contains("AGENTE ATIVO"))
    );
    assert!(status.available && status.enabled);
    assert_eq!(status.decisions, 0);
    commands.spawn(Screenshot::primary_window())
        .observe(bevy::render::view::screenshot::save_to_disk(artifacts::path("agent-status.png")))
        .observe(|event: On<ScreenshotCaptured>, mut exit: MessageWriter<AppExit>| {
            let image = &event.image;
            let mut ink = 0;
            for y in 75..150.min(image.height()) {
                for x in 0..800.min(image.width()) {
                    let pixel = image.get_color_at(x, y).unwrap().to_srgba();
                    if pixel.red < 0.65 && pixel.green < 0.65 && pixel.blue < 0.65 { ink += 1; }
                }
            }
            assert!(ink > 100, "Agent status text must be present in the rendered frame");
            println!("Verified visible agent status and continued simulation without a service ({ink} text pixels)");
            exit.write(AppExit::Success);
        });
    flow.advance();
}

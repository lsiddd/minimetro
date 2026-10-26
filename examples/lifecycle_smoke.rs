//! Native UI regression: click Play, inspect HUD/ring, pause, lose and restart.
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
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
    time::TimeUpdateStrategy,
};
use mini_metro::{
    application::session::SessionAction,
    game::{
        network::Network,
        passengers::{Passenger, PassengerDemand, PassengerStats, StationQueue},
        state::{
            GameClock, GameResult, GameState, OVERCROWDING_DEFEAT_SECONDS, OVERCROWDING_SECONDS,
            Overcrowding,
        },
        stations::{Shape, Station},
    },
    presentation::{interaction::UiButton, scene::MapCamera},
};
use std::time::Duration;

#[derive(Resource, Default)]
struct Scenario {
    origin: Option<Entity>,
    paused_clock: f64,
    paused_pressure: f32,
    captures: usize,
    behind_clock: Option<Entity>,
}
#[derive(SystemParam)]
struct Scene<'w, 's> {
    window: Single<'w, 's, &'static mut Window>,
    camera: Single<'w, 's, (&'static Camera, &'static GlobalTransform), With<MapCamera>>,
    texts: Query<'w, 's, (&'static Text2d, &'static GlobalTransform)>,
    buttons: Query<'w, 's, (&'static UiButton, &'static GlobalTransform)>,
    stations: Query<
        'w,
        's,
        (
            Entity,
            &'static Station,
            &'static mut StationQueue,
            &'static mut Overcrowding,
        ),
    >,
    network: ResMut<'w, Network>,
    demand: ResMut<'w, PassengerDemand>,
    stats: ResMut<'w, PassengerStats>,
    usage: Res<'w, mini_metro::game::fleet::FleetUsage>,
    tunnels: Res<'w, mini_metro::game::terrain::TunnelUsage>,
    interchanges: Res<'w, mini_metro::game::interchanges::InterchangeUsage>,
    clock: Res<'w, GameClock>,
    time: Res<'w, Time<Virtual>>,
    result: Res<'w, GameResult>,
    state: Res<'w, State<GameState>>,
    mouse: ResMut<'w, ButtonInput<MouseButton>>,
    keys: ResMut<'w, ButtonInput<KeyCode>>,
    pointer: Res<'w, mini_metro::presentation::input::PointerState>,
}
fn main() {
    mini_metro::build_app()
        .add_plugins(scenario::SupportPlugin)
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1.0 / 60.0,
        )))
        .init_resource::<Scenario>()
        .add_systems(
            PreUpdate,
            (small_viewport, drive.run_if(scenario::ready))
                .chain()
                .after(InputSystems),
        )
        .run();
}
fn small_viewport(
    mut camera: Single<&mut Camera, With<MapCamera>>,
    window: Single<&Window>,
    mut configured: Local<bool>,
) {
    if !*configured && std::env::args().any(|arg| arg == "--small") {
        let dpi = window.scale_factor();
        camera.viewport = Some(bevy::camera::Viewport {
            physical_size: UVec2::new((640. * dpi) as u32, (480. * dpi) as u32),
            ..default()
        });
        *configured = true;
    }
}
fn project(scene: &Scene, p: Vec2) -> Vec2 {
    let (camera, global) = *scene.camera;
    camera.world_to_viewport(global, p.extend(51.0)).unwrap() * scene.window.scale_factor()
}
fn click(scene: &mut Scene, action: SessionAction) {
    let (_, transform) = scene
        .buttons
        .iter()
        .find(|(button, _)| button.action == action)
        .expect("Visible action button");
    let (camera, global) = *scene.camera;
    let cursor = camera
        .world_to_viewport(global, transform.translation())
        .unwrap();
    let window = scene.window.bypass_change_detection();
    window.focused = true;
    window.set_cursor_position(Some(cursor));
    scene.mouse.press(MouseButton::Left);
}
fn capture(commands: &mut Commands, path: &'static str, center: Vec2, ring: Option<Vec2>) {
    let compact = std::env::args().any(|arg| arg == "--small");
    let output = if compact {
        path.replace(".png", "-small.png")
    } else {
        path.to_owned()
    };
    commands.spawn(Screenshot::primary_window()).observe(
        move |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
            let image = &event.image;
            image
                .clone()
                .try_into_dynamic()
                .unwrap()
                .save(artifacts::path(&output))
                .unwrap();
            let mut ink = 0;
            for y in (center.y as u32).saturating_sub(25)
                ..=(center.y as u32 + 25).min(image.height() - 1)
            {
                for x in (center.x as u32).saturating_sub(180)
                    ..=(center.x as u32 + 180).min(image.width() - 1)
                {
                    let c = image.get_color_at(x, y).unwrap().to_srgba();
                    if c.red < 0.35 && c.green < 0.35 && c.blue < 0.35 {
                        ink += 1;
                    }
                }
            }
            assert!(
                ink > if compact { 25 } else { 100 },
                "Expected visible UI text in {path}, got {ink} pixels"
            );
            if let Some(p) = ring {
                let c = image
                    .get_color_at(p.x as u32, p.y as u32)
                    .unwrap()
                    .to_srgba();
                assert!(
                    (0.25..0.7).contains(&c.red)
                        && (c.red - c.green).abs() < 0.1
                        && (c.green - c.blue).abs() < 0.1,
                    "Expected visible gray countdown sector: {c:?}"
                );
            }
            scenario.captures += 1;
        },
    );
}
fn drive(
    mut scenario: ResMut<Scenario>,
    mut scene: Scene,
    mut commands: Commands,
    mut exit: MessageWriter<AppExit>,
    mut flow: ResMut<scenario::Flow>,
) {
    scene.window.bypass_change_detection().focused = true;
    let stage = flow.step(&[
        "capture menu",
        "apply NewGame",
        "release Left",
        "verify deliveries",
        "apply ToggleSpeed",
        "release Left (2)",
        "apply ToggleSpeed (2)",
        "release Left (3)",
        "verify state",
        "apply ToggleNight",
        "apply Pause",
        "apply Pause (2)",
        "release Left (4)",
        "apply ToggleNight (2)",
        "release Digit2",
        "release Digit2 (2)",
        "release Left (5)",
        "verify state (2)",
        "verify state (3)",
        "apply Resume",
        "release Left (6)",
        "verify state (4)",
        "capture game over",
        "apply NewGame (2)",
        "release Left (7)",
        "verify passengers",
        "apply Menu",
        "release Left (8)",
        "verify state (5)",
        "apply Resume (2)",
        "release Left (9)",
        "verify state (6)",
    ]);

    match stage {
        "capture menu" => {
            await_equal!(flow, *scene.state.get(), GameState::Menu);
            await_equal!(flow, scene.clock.elapsed, 0.0);
            capture(
                &mut commands,
                "/tmp/mini-metro-menu.png",
                project(&scene, Vec2::new(0.0, 125.0)),
                None,
            );
        }
        "apply NewGame" | "apply NewGame (2)" => {
            await_scene_click!(flow, scene, SessionAction::NewGame)
        }
        "release Left" | "release Left (2)" | "release Left (3)" | "release Left (5)"
        | "release Left (6)" | "release Left (7)" | "release Left (8)" | "release Left (9)" => {
            scene.mouse.release(MouseButton::Left)
        }
        "verify deliveries" => {
            await_equal!(flow, *scene.state.get(), GameState::Playing);
            scene.demand.enabled = false;
            let ids: Vec<_> = scene.stations.iter().map(|(e, _, _, _)| e).collect();
            scenario.origin = Some(ids[0]);
            scene.network.lines[0].stops = vec![ids[1], ids[2]];
            let (_, station, mut queue, mut pressure) = scene.stations.get_mut(ids[0]).unwrap();
            let destination = if station.shape == Shape::Square {
                Shape::Circle
            } else {
                Shape::Square
            };
            queue.passengers.extend([Passenger::new(destination); 7]);
            pressure.seconds = OVERCROWDING_SECONDS * 0.55;
            scene.stats.generated = 49;
            scene.stats.delivered = 42;
        }
        "apply ToggleSpeed" => await_scene_click!(flow, scene, SessionAction::ToggleSpeed),
        "apply ToggleSpeed (2)" => {
            await_equal!(flow, scene.time.relative_speed(), 2.);
            await_scene_click!(flow, scene, SessionAction::ToggleSpeed);
        }
        "verify state" => await_equal!(flow, scene.time.relative_speed(), 1.),
        "apply ToggleNight" => {
            let (_, station, _, pressure) = scene.stations.get(scenario.origin.unwrap()).unwrap();
            await_condition!(flow, pressure.seconds > 19.0);
            let score = scene
                .texts
                .iter()
                .find(|(text, _)| text.0 == "42")
                .expect("Current delivered score in the HUD")
                .1
                .translation()
                .truncate();
            await_condition!(
                flow,
                score.x > 0. && score.y > 200.,
                "Score must stay in the upper-right HUD"
            );
            for (x, value) in [
                (-235., scene.usage.locomotives_free.to_string()),
                (-180., scene.usage.carriages_free.to_string()),
                (-125., scene.interchanges.free.to_string()),
                (280., scene.tunnels.available.to_string()),
            ] {
                await_condition!(
                    flow,
                    scene.texts.iter().any(|(text, transform)| text.0 == value
                        && transform
                            .translation()
                            .truncate()
                            .distance(Vec2::new(x, -309.))
                            < 0.01),
                    "Missing resource counter {value} at {x}"
                );
            }
            if std::env::args().any(|arg| arg == "--small") {
                await_equal!(
                    flow,
                    scene.camera.0.logical_viewport_size().unwrap().as_uvec2(),
                    UVec2::new(640, 480)
                );
            }
            await_condition!(
                flow,
                !scene
                    .buttons
                    .iter()
                    .any(|(button, _)| button.action == SessionAction::ToggleNight)
            );
            capture(
                &mut commands,
                "/tmp/mini-metro-gameplay.png",
                project(&scene, score),
                Some(project(&scene, station.position + Vec2::new(23.0, 0.0))),
            );
        }
        "apply Pause" => {
            let point = scene
                .buttons
                .iter()
                .find(|(button, _)| button.action == SessionAction::Pause)
                .unwrap()
                .1
                .translation()
                .truncate();
            scenario.behind_clock = Some(
                commands
                    .spawn(Station {
                        shape: Shape::Circle,
                        position: point,
                    })
                    .id(),
            );
        }
        "apply Pause (2)" => await_scene_click!(flow, scene, SessionAction::Pause),
        "release Left (4)" => {
            await_condition!(
                flow,
                scene.pointer.draft.is_none(),
                "Clicking the clock must not edit the station behind it"
            );
            commands
                .entity(scenario.behind_clock.take().unwrap())
                .despawn();
            scene.mouse.release(MouseButton::Left);
        }
        "apply ToggleNight (2)" => {
            await_equal!(flow, *scene.state.get(), GameState::Paused);
            await_condition!(
                flow,
                scene
                    .buttons
                    .iter()
                    .any(|(button, _)| button.action == SessionAction::ToggleNight)
            );
            scenario.paused_clock = scene.clock.elapsed;
            scenario.paused_pressure = scene
                .stations
                .get(scenario.origin.unwrap())
                .unwrap()
                .3
                .seconds;
        }
        "release Digit2" | "release Digit2 (2)" => {
            let p = scene
                .stations
                .iter()
                .nth(if stage == "release Digit2" { 1 } else { 2 })
                .unwrap()
                .1
                .position;
            let (camera, global) = *scene.camera;
            let cursor = camera.world_to_viewport(global, p.extend(0.0)).unwrap();
            let window = scene.window.bypass_change_detection();
            window.focused = true;
            window.set_cursor_position(Some(cursor));
            if stage == "release Digit2" {
                scene.keys.press(KeyCode::Digit2);
                scene.mouse.press(MouseButton::Left);
            } else {
                scene.keys.release(KeyCode::Digit2);
            }
        }
        "verify state (2)" => {
            await_equal!(
                flow,
                scene.network.lines[1].stops.len(),
                2,
                "Paused map should remain editable"
            );
        }
        "verify state (3)" => {
            assert_eq!(scene.clock.elapsed, scenario.paused_clock);
            await_equal!(
                flow,
                scene
                    .stations
                    .get(scenario.origin.unwrap())
                    .unwrap()
                    .3
                    .seconds,
                scenario.paused_pressure
            );
        }
        "apply Resume" | "apply Resume (2)" => {
            await_scene_click!(flow, scene, SessionAction::Resume)
        }
        "verify state (4)" => {
            await_equal!(flow, *scene.state.get(), GameState::Playing);
            scene
                .stations
                .get_mut(scenario.origin.unwrap())
                .unwrap()
                .3
                .seconds = OVERCROWDING_DEFEAT_SECONDS - 0.001;
        }
        "capture game over" => {
            await_equal!(flow, *scene.state.get(), GameState::GameOver);
            await_equal!(flow, scene.result.delivered, 42);
            capture(
                &mut commands,
                "/tmp/mini-metro-game-over.png",
                project(&scene, Vec2::new(0.0, 150.0)),
                None,
            );
        }
        "verify passengers" => {
            await_equal!(flow, *scene.state.get(), GameState::Playing);
            await_equal!(flow, scene.stats.generated, 0);
            await_condition!(flow, scene.result.station.is_none());
            await_equal!(flow, scene.stations.iter().count(), 3);
            await_condition!(
                flow,
                scene
                    .stations
                    .iter()
                    .all(|(_, _, q, p)| q.passengers.is_empty() && p.seconds == 0.0)
            );
            await_condition!(flow, scene.network.lines.iter().all(|l| l.stops.is_empty()));
        }
        "apply Menu" => await_scene_click!(flow, scene, SessionAction::Menu),
        "verify state (5)" => await_equal!(flow, *scene.state.get(), GameState::Menu),
        "verify state (6)" => await_equal!(flow, *scene.state.get(), GameState::Playing),
        _ => return,
    }
    flow.advance();
    if stage == "verify state (6)" && scenario.captures == 3 {
        println!("Verified native lifecycle, pause edits, defeat, restart and resume");
        exit.write(AppExit::Success);
    }
}

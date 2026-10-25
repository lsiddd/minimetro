//! Native camera expansion, fixed-size HUD, pointer projection and restart regression.
#[path = "support/artifacts.rs"]
mod artifacts;
#[macro_use]
#[path = "support/scenario.rs"]
mod scenario;
use bevy::{
    app::AppExit,
    input::InputSystems,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
    time::TimeUpdateStrategy,
};
use mini_metro::{
    application::{session::SessionAction, settings::AudioSettings},
    game::{
        modes::{GameMode, ModeSelection},
        network::{LINE_COLORS, Network},
        passengers::PassengerDemand,
        state::{DAY_SECONDS, GameClock, GameState, SessionStatus},
        stations::{Shape, Station},
        terrain::Terrain,
    },
    presentation::{
        interaction::UiButton,
        layout::palette_position,
        scene::MapCamera,
        vehicle_input::{VehicleDragState, VehicleTarget},
        view::MapView,
    },
};
#[derive(Resource, Default)]
struct Scenario {
    stations: Vec<Entity>,
    captures: usize,
    palette: Option<Vec2>,
    frozen: f64,
}
fn main() {
    mini_metro::build_app()
        .add_plugins(scenario::SupportPlugin)
        .insert_state(GameState::Playing)
        .insert_resource(SessionStatus { started: true })
        .insert_resource(ModeSelection {
            selected: GameMode::Endless,
            active: GameMode::Endless,
        })
        .insert_resource(AudioSettings {
            enabled: false,
            ..default()
        })
        .insert_resource(TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_secs_f64(0.05),
        ))
        .init_resource::<Scenario>()
        .add_systems(PreUpdate, drive.after(InputSystems).run_if(scenario::ready))
        .run();
}
fn screen(world: &mut World, point: Vec2) -> Vec2 {
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
    let (camera, global) = cameras.single(world).unwrap();
    camera.world_to_viewport(global, point.extend(0.)).unwrap()
}
fn pointer(world: &mut World, point: Vec2) {
    let cursor = screen(world, point);
    let mut windows = world.query::<&mut Window>();
    let mut window = windows.single_mut(world).unwrap();
    let window = window.bypass_change_detection();
    window.focused = true;
    window.set_cursor_position(Some(cursor));
}
fn click(world: &mut World, point: Vec2) {
    pointer(world, point);
    world
        .resource_mut::<ButtonInput<MouseButton>>()
        .press(MouseButton::Left);
}
fn release(world: &mut World) {
    world
        .resource_mut::<ButtonInput<MouseButton>>()
        .release(MouseButton::Left);
}
fn capture(world: &mut World, output: &'static str) {
    let scale = world.resource::<MapView>().scale;
    let palette = screen(world, palette_position(0, 3) * scale);
    if let Some(early) = world.resource::<Scenario>().palette {
        assert!(
            early.distance(palette) < 0.01,
            "HUD palette moved during zoom"
        );
    } else {
        world.resource_mut::<Scenario>().palette = Some(palette);
    }
    let mut windows = world.query::<&Window>();
    let pixel = palette * windows.single(world).unwrap().scale_factor();
    world.spawn(Screenshot::primary_window()).observe(
        move |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
            let color = event
                .image
                .get_color_at(pixel.x as u32, pixel.y as u32)
                .unwrap()
                .to_srgba();
            let expected = LINE_COLORS[0].to_srgba();
            assert!(
                (color.red - expected.red).abs()
                    + (color.green - expected.green).abs()
                    + (color.blue - expected.blue).abs()
                    < 0.05
            );
            event
                .image
                .clone()
                .try_into_dynamic()
                .unwrap()
                .save(artifacts::path(output))
                .unwrap();
            scenario.captures += 1;
        },
    );
}
fn drive(world: &mut World) {
    world.resource_scope(|world, mut flow: Mut<scenario::Flow>| advance_scenario(world, &mut flow));
}

fn advance_scenario(world: &mut World, flow: &mut scenario::Flow) {
    scenario::focus(world);
    let stage = flow.step(&[
        "configure city",
        "capture view start",
        "advance game clock",
        "configure city (2)",
        "capture view expanded",
        "apply fixture change",
        "verify state",
        "apply fixture change (2)",
        "aim pointer",
        "apply fixture change (3)",
        "verify state (2)",
        "apply fixture change (4)",
        "aim pointer (2)",
        "verify state (3)",
        "apply fixture change (5)",
        "apply Pause",
        "apply fixture change (6)",
        "record frozen state",
        "apply NewGame",
        "verify state (4)",
        "verify state (5)",
    ]);

    match stage {
        "configure city" => {
            let old = world
                .query_filtered::<Entity, With<Station>>()
                .iter(world)
                .collect::<Vec<_>>();
            for entity in old {
                world.despawn(entity);
            }
            world.resource_mut::<PassengerDemand>().enabled = false;
            *world.resource_mut::<Terrain>() = Terrain { river: None };
            let stations = [
                (Shape::Circle, Vec2::new(-240., -100.)),
                (Shape::Triangle, Vec2::new(0., 100.)),
                (Shape::Square, Vec2::new(320., -100.)),
            ]
            .into_iter()
            .map(|(shape, position)| world.spawn(Station { shape, position }).id())
            .collect::<Vec<_>>();
            world.resource_mut::<Network>().lines[0].stops = stations[..2].to_vec();
            world.resource_mut::<Scenario>().stations = stations;
        }
        "capture view start" => capture(world, "/tmp/mini-metro-view-start.png"),
        "advance game clock" => world.resource_mut::<GameClock>().elapsed = 56. * DAY_SECONDS,
        "configure city (2)" => {
            await_equal!(flow, world.resource::<MapView>().scale, 1.8);
            let camera = world
                .query_filtered::<&Projection, With<MapCamera>>()
                .single(world)
                .unwrap();
            await_condition!(
                flow,
                matches!(camera, Projection::Orthographic(projection) if projection.scale == 1.8)
            );
            world.spawn(Station {
                shape: Shape::Diamond,
                position: Vec2::new(600., 300.),
            });
        }
        "capture view expanded" => capture(world, "/tmp/mini-metro-view-expanded.png"),
        "apply fixture change" => {
            let scale = world.resource::<MapView>().scale;
            click(world, palette_position(1, 3) * scale);
        }
        "verify state" => {
            release(world);
            await_equal!(flow, world.resource::<Network>().selected, 1);
        }
        "apply fixture change (2)" => click(world, Vec2::new(0., 100.)),
        "aim pointer" => pointer(world, Vec2::new(320., -100.)),
        "apply fixture change (3)" | "apply fixture change (5)" | "apply fixture change (6)" => {
            release(world)
        }
        "verify state (2)" => {
            let ids = &world.resource::<Scenario>().stations;
            await_equal!(flow, world.resource::<Network>().lines[1].stops, ids[1..]);
        }
        "apply fixture change (4)" => {
            let position = world
                .query::<(&UiButton, &GlobalTransform)>()
                .iter(world)
                .find(|(b, _)| b.action == SessionAction::DeployTrain)
                .map(|(_, t)| t.translation().truncate());
            let Some(position) = position else {
                return;
            };
            click(world, position);
        }
        "aim pointer (2)" => pointer(world, Vec2::new(100., 0.)),
        "verify state (3)" => await_condition!(
            flow,
            matches!(world.resource::<VehicleDragState>().drag.and_then(|d| d.target), Some(VehicleTarget::Rail(target)) if target.line == 1)
        ),
        "apply Pause" => {
            let scale = world.resource::<MapView>().scale;
            let position = world
                .query::<(&mini_metro::presentation::interaction::UiButton, &Transform)>()
                .iter(world)
                .find(|(button, _)| button.action == SessionAction::Pause)
                .unwrap()
                .1
                .translation
                .truncate();
            click(world, position * scale);
        }
        "record frozen state" => {
            world.resource_mut::<Scenario>().frozen = world.resource::<GameClock>().elapsed;
        }
        "apply NewGame" => {
            await_equal!(
                flow,
                *world.resource::<State<GameState>>().get(),
                GameState::Paused
            );
            await_equal!(
                flow,
                world.resource::<GameClock>().elapsed,
                world.resource::<Scenario>().frozen
            );
            world.write_message(SessionAction::NewGame);
        }
        "verify state (4)" => {
            await_equal!(flow, world.resource::<MapView>().scale, 1.);
            await_condition!(flow, world.resource::<GameClock>().elapsed < 1.);
        }
        "verify state (5)" => {
            await_equal!(flow, world.resource::<Scenario>().captures, 2);
            println!(
                "Verified expanding camera, stable HUD pixels, late-game palette and route picking, locomotive placement, pause and restart"
            );
            world.write_message(AppExit::Success);
        }
        _ => return,
    }
    flow.advance();
}

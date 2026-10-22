//! Native verification of full-line stock/moving-train rejection and same-line moves.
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
    application::session::SessionAction,
    application::settings::AudioSettings,
    game::{
        fleet::{Fleet, FleetUsage},
        network::Network,
        passengers::PassengerDemand,
        simulation::Train,
        state::{GameState, SessionStatus},
        stations::{Shape, Station},
        terrain::Terrain,
        transfers::{PendingTransfer, RailPlacement, VehicleCommand},
    },
    presentation::{
        interaction::UiButton,
        scene::MapCamera,
        vehicle_input::{VehicleDragState, VehicleTarget},
    },
};
#[derive(Resource, Default)]
struct Scenario {
    ids: Vec<Entity>,
    red: Option<Entity>,
    yellow: Option<Entity>,
    captured: bool,
}
fn main() {
    mini_metro::build_app()
        .add_plugins(scenario::SupportPlugin)
        .insert_state(GameState::Paused)
        .insert_resource(SessionStatus { started: true })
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
fn point(world: &mut World, point: Vec2) {
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
    let (camera, global) = cameras.single(world).unwrap();
    let cursor = camera.world_to_viewport(global, point.extend(0.)).unwrap();
    let mut windows = world.query::<&mut Window>();
    let mut window = windows.single_mut(world).unwrap();
    let window = window.bypass_change_detection();
    window.focused = true;
    window.set_cursor_position(Some(cursor));
}
fn press(world: &mut World, position: Vec2) {
    point(world, position);
    world
        .resource_mut::<ButtonInput<MouseButton>>()
        .press(MouseButton::Left);
}

fn press_stock(world: &mut World) {
    let position = world
        .query::<(&UiButton, &GlobalTransform)>()
        .iter(world)
        .find(|(button, _)| button.action == SessionAction::DeployTrain)
        .expect("Locomotive stock button")
        .1
        .translation()
        .truncate();
    press(world, position);
}
fn release(world: &mut World) {
    world
        .resource_mut::<ButtonInput<MouseButton>>()
        .release(MouseButton::Left);
}
fn vehicle(world: &mut World, entity: Entity) {
    let position = world
        .get::<Transform>(entity)
        .unwrap()
        .translation
        .truncate();
    press(world, position);
}
fn verify(world: &mut World) {
    assert_eq!(
        world
            .query::<&Train>()
            .iter(world)
            .filter(|train| train.line == 0)
            .count(),
        4
    );
    assert_eq!(
        world
            .query::<&Train>()
            .iter(world)
            .filter(|train| train.line == 1)
            .count(),
        1
    );
    assert_eq!(world.resource::<FleetUsage>().line_load.0[..2], [4, 1]);
}
fn drive(world: &mut World) {
    world.resource_scope(|world, mut flow: Mut<scenario::Flow>| advance_scenario(world, &mut flow));
}

fn advance_scenario(world: &mut World, flow: &mut scenario::Flow) {
    scenario::focus(world);
    let stage = flow.step(&[
        "configure city",
        "verify state",
        "begin drag",
        "aim pointer",
        "capture line limit",
        "apply fixture change",
        "verify state (2)",
        "begin drag (2)",
        "aim pointer (2)",
        "verify state (3)",
        "apply fixture change (2)",
        "verify state (4)",
        "begin drag (3)",
        "aim pointer (3)",
        "verify state (5)",
        "apply fixture change (3)",
        "verify state (6)",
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
            *world.resource_mut::<Terrain>() = Terrain { river: None };
            world.resource_mut::<PassengerDemand>().enabled = false;
            world.resource_mut::<Fleet>().locomotives = 12;
            let ids = [
                (Shape::Circle, Vec2::new(-300., 0.)),
                (Shape::Triangle, Vec2::new(300., 0.)),
                (Shape::Square, Vec2::new(0., 160.)),
            ]
            .into_iter()
            .map(|(shape, position)| world.spawn(Station { shape, position }).id())
            .collect::<Vec<_>>();
            world.resource_mut::<Network>().lines[0].stops = ids[..2].to_vec();
            world.resource_mut::<Network>().lines[1].stops = vec![ids[0], ids[2]];
            for distance in [80., 180., 280., 380., 480.] {
                world.write_message(VehicleCommand::Deploy(RailPlacement {
                    line: 0,
                    from: ids[0],
                    to: ids[1],
                    distance,
                }));
            }
            world.write_message(VehicleCommand::Deploy(RailPlacement {
                line: 1,
                from: ids[0],
                to: ids[2],
                distance: 80.,
            }));
            world.resource_mut::<Scenario>().ids = ids;
        }
        "verify state" => {
            verify(world);
            let vehicles = world
                .query::<(Entity, &Train)>()
                .iter(world)
                .map(|(entity, train)| (entity, train.line, train.distance))
                .collect::<Vec<_>>();
            world.resource_mut::<Scenario>().red = Some(
                vehicles
                    .iter()
                    .find(|(_, line, distance)| *line == 0 && *distance == 80.)
                    .unwrap()
                    .0,
            );
            world.resource_mut::<Scenario>().yellow =
                Some(vehicles.iter().find(|(_, line, _)| *line == 1).unwrap().0);
            await_condition!(
                flow,
                world
                    .query::<&Text2d>()
                    .iter(world)
                    .any(|text| text.0 == "Linha 1: 4/4 locomotivas")
            );
        }
        "begin drag" => press_stock(world),
        "aim pointer" | "aim pointer (2)" | "aim pointer (3)" => point(world, Vec2::new(150., 0.)),
        "capture line limit" => {
            await_condition!(
                flow,
                world
                    .resource::<VehicleDragState>()
                    .drag
                    .unwrap()
                    .target
                    .is_none()
            );
            let mut cameras =
                world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
            let (camera, global) = cameras.single(world).unwrap();
            let pixel = camera
                .world_to_viewport(global, Vec3::new(-170., 0., 1.))
                .unwrap();
            let mut windows = world.query::<&Window>();
            let pixel = pixel * windows.single(world).unwrap().scale_factor();
            world.spawn(Screenshot::primary_window()).observe(
                move |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
                    let color = event
                        .image
                        .get_color_at(pixel.x as u32, pixel.y as u32)
                        .unwrap()
                        .to_srgba();
                    assert!(
                        color.red > 0.8 && color.green < 0.4 && color.blue < 0.4,
                        "Rail disappeared during the stock drag"
                    );
                    event
                        .image
                        .clone()
                        .try_into_dynamic()
                        .unwrap()
                        .save(artifacts::path("/tmp/mini-metro-line-limit.png"))
                        .unwrap();
                    scenario.captured = true;
                },
            );
        }
        "apply fixture change" | "apply fixture change (2)" | "apply fixture change (3)" => {
            release(world)
        }
        "verify state (2)" => {
            verify(world);
            await_equal!(flow, world.resource::<FleetUsage>().locomotives_free, 7);
        }
        "begin drag (2)" => vehicle(world, world.resource::<Scenario>().yellow.unwrap()),
        "verify state (3)" => await_condition!(
            flow,
            world
                .resource::<VehicleDragState>()
                .drag
                .unwrap()
                .target
                .is_none()
        ),
        "verify state (4)" => {
            verify(world);
            await_condition!(
                flow,
                world
                    .query::<&PendingTransfer>()
                    .iter(world)
                    .next()
                    .is_none()
            );
        }
        "begin drag (3)" => vehicle(world, world.resource::<Scenario>().red.unwrap()),
        "verify state (5)" => await_condition!(
            flow,
            matches!(world.resource::<VehicleDragState>().drag.unwrap().target, Some(VehicleTarget::Rail(target)) if target.line == 0)
        ),
        "verify state (6)" => {
            verify(world);
            await_condition!(
                flow,
                world
                    .get::<PendingTransfer>(world.resource::<Scenario>().red.unwrap())
                    .is_some()
            );
            await_condition!(flow, world.resource::<Scenario>().captured);
            println!(
                "Verified four-slot HUD, fifth locomotive rejection, full-line stock and vehicle drag previews, same-line repositioning and conserved inventory"
            );
            world.write_message(AppExit::Success);
        }
        _ => return,
    }
    flow.advance();
}

//! Native drags exercise stock placement, cancellation and occupied vehicle transfers.
use crate::artifacts;
use crate::scenario;
use bevy::{
    app::RunFixedMainLoopSystems,
    ecs::system::SystemParam,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
    time::TimeUpdateStrategy,
};
use mini_metro::{
    application::session::SessionAction,
    game::{
        fleet::{Fleet, FleetUsage, RollingStock, TrainTrail},
        network::Network,
        passengers::{Onboard, Passenger, PassengerDemand, PassengerStats, StationQueue},
        simulation::Train,
        state::{GameState, SessionStatus},
        stations::{Shape, Station},
        terrain::Terrain,
        transfers::PendingTransfer,
    },
    presentation::{interaction::UiButton, scene::MapCamera, vehicle_input::VehicleDragState},
};
use std::time::Duration;

// The simulation still runs at its native fixed rate between observations.
const TRAVEL_OBSERVATION_INTERVAL: Duration = Duration::from_millis(500);

#[derive(Resource, Default)]
struct Scenario {
    source: Option<Entity>,
    target: Option<Entity>,
    captures: usize,
}
type Actors<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static Train,
        &'static RollingStock,
        &'static TrainTrail,
        &'static Transform,
        &'static Onboard,
        Option<&'static PendingTransfer>,
    ),
>;
#[derive(SystemParam)]
struct Scene<'w, 's> {
    frame_time: ResMut<'w, TimeUpdateStrategy>,
    fixed: Res<'w, Time<Fixed>>,
    window: Single<'w, 's, &'static mut Window>,
    camera: Single<'w, 's, (&'static Camera, &'static GlobalTransform), With<MapCamera>>,
    buttons: Query<'w, 's, (&'static UiButton, &'static GlobalTransform)>,
    stations: Query<'w, 's, (Entity, &'static Station, &'static mut StationQueue)>,
    actors: Actors<'w, 's>,
    network: ResMut<'w, Network>,
    fleet: ResMut<'w, Fleet>,
    usage: Res<'w, FleetUsage>,
    stats: ResMut<'w, PassengerStats>,
    state: Res<'w, State<GameState>>,
    drag: Res<'w, VehicleDragState>,
    keys: ResMut<'w, ButtonInput<KeyCode>>,
    mouse: ResMut<'w, ButtonInput<MouseButton>>,
}
pub fn scenario_main() {
    let mut demand = PassengerDemand::seeded(1);
    demand.enabled = false;
    mini_metro::build_app()
        .add_plugins(scenario::media_support)
        .insert_state(GameState::Playing)
        .insert_resource(SessionStatus { started: true })
        .insert_resource(Terrain::default())
        .insert_resource(demand)
        .insert_resource(Time::<Virtual>::from_max_delta(TRAVEL_OBSERVATION_INTERVAL))
        .init_resource::<Scenario>()
        .add_systems(
            RunFixedMainLoop,
            drive
                .in_set(RunFixedMainLoopSystems::AfterFixedMainLoop)
                .run_if(scenario::observing_media),
        )
        .run();
}
fn point(scene: &mut Scene, p: Vec2) {
    let (camera, global) = *scene.camera;
    let cursor = camera.world_to_viewport(global, p.extend(0.0)).unwrap();
    let window = scene.window.bypass_change_detection();
    window.focused = true;
    window.set_cursor_position(Some(cursor));
}
fn button(scene: &mut Scene, action: SessionAction) {
    let p = scene
        .buttons
        .iter()
        .find(|(b, _)| b.action == action)
        .unwrap()
        .1
        .translation()
        .truncate();
    point(scene, p);
}
fn screen(scene: &Scene, p: Vec2) -> Vec2 {
    let (camera, global) = *scene.camera;
    camera.world_to_viewport(global, p.extend(4.0)).unwrap() * scene.window.scale_factor()
}
fn capture(commands: &mut Commands, path: &'static str, blue: Vec2) {
    commands.spawn(Screenshot::primary_window()).observe(
        move |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
            let image = &event.image;
            artifacts::save(image, path);
            let c = image
                .get_color_at(blue.x as u32, blue.y as u32)
                .unwrap()
                .to_srgba();
            assert!(
                c.blue > c.red + 0.15,
                "Expected a blue preview or repainted vehicle at {blue:?}, got {c:?}"
            );
            scenario.captures += 1;
        },
    );
}
fn drive(
    mut scenario: ResMut<Scenario>,
    mut flow: ResMut<scenario::Flow>,
    mut scene: Scene,
    mut commands: Commands,
) {
    scene.window.bypass_change_detection().focused = true;
    let stage = flow.step(&[
        "create city",
        "build routes",
        "trains available",
        "take carriage stock",
        "aim carriage at red rail",
        "drop carriage",
        "carriage attached and queue seeded",
        "take locomotive stock to cancel",
        "capture blue preview",
        "cancel preview",
        "release cancelled drag",
        "release Escape",
        "verify cancellation",
        "take loaded source carriage",
        "aim carriage at blue rail",
        "drop loaded carriage",
        "carriage transfer deferred",
        "carriage transferred at station",
        "take loaded locomotive",
        "aim locomotive at blue rail",
        "drop loaded locomotive",
        "locomotive transfer deferred",
        "locomotive transferred at station",
        "take final locomotive stock",
        "aim stock at red rail",
        "drop final locomotive",
        "verify full locomotive stock",
        "take target carriage",
        "aim carriage at stock",
        "drop carriage into stock",
        "carriage recall deferred",
        "verify returned inventory",
    ]);
    // Poll travel after motion has finished for this frame. Pointer hits then
    // use the same train poses as the game's subsequent input adapter.
    let tick = scene.fixed.timestep();
    if matches!(
        stage,
        "take loaded source carriage"
            | "carriage transferred at station"
            | "take loaded locomotive"
            | "locomotive transferred at station"
            | "take target carriage"
            | "verify returned inventory"
    ) {
        *scene.frame_time = TimeUpdateStrategy::ManualDuration(TRAVEL_OBSERVATION_INTERVAL);
    }
    if !match stage {
        "build routes" => scene.stations.iter().count() == 4,
        "trains available" => {
            scene.actors.iter().any(|(_, t, _, _, _, _, _)| t.line == 0)
                && scene.actors.iter().any(|(_, t, _, _, _, _, _)| t.line == 2)
        }
        "carriage attached and queue seeded" => scene
            .actors
            .get(scenario.source.unwrap())
            .is_ok_and(|a| a.2.carriages == 1),
        "capture blue preview" => scene.drag.drag.is_some(),
        "cancel preview" => scenario.captures == 1,
        "take final locomotive stock" => scenario.captures == 2,
        "verify cancellation" => scene.drag.drag.is_none(),
        "take loaded source carriage" => scene
            .actors
            .get(scenario.source.unwrap())
            .is_ok_and(|a| a.5.passengers.len() == 12 && a.1.distance > 100.0),
        "carriage transfer deferred" => scene
            .actors
            .get(scenario.source.unwrap())
            .is_ok_and(|a| a.6.is_some()),
        "carriage transferred at station" => {
            scene
                .actors
                .get(scenario.source.unwrap())
                .is_ok_and(|a| a.2.carriages == 0 && a.6.is_none())
                && scene
                    .actors
                    .get(scenario.target.unwrap())
                    .is_ok_and(|a| a.2.carriages == 1)
        }
        "take loaded locomotive" => scene
            .actors
            .get(scenario.source.unwrap())
            .is_ok_and(|a| a.5.passengers.len() == 6 && a.1.distance > 45.0 && a.1.dwell == 0.0),
        "locomotive transfer deferred" => scene
            .actors
            .get(scenario.source.unwrap())
            .is_ok_and(|a| a.6.is_some()),
        "locomotive transferred at station" => scene
            .actors
            .get(scenario.source.unwrap())
            .is_ok_and(|a| a.1.line == 2 && a.6.is_none()),
        "verify full locomotive stock" => {
            scene.actors.iter().count() == 3 && scene.usage.locomotives_free == 0
        }
        "carriage recall deferred" => scene
            .actors
            .get(scenario.target.unwrap())
            .is_ok_and(|a| a.6.is_some()),
        "verify returned inventory" => scene.usage.carriages_free == 1 && scenario.captures == 2,
        _ => true,
    } {
        return;
    }
    match stage {
        "create city" => {
            for (e, _, _) in &scene.stations {
                commands.entity(e).despawn();
            }
            for (position, shape) in [
                (Vec2::new(-250.0, -90.0), Shape::Circle),
                (Vec2::new(20.0, -90.0), Shape::Triangle),
                (Vec2::new(280.0, -90.0), Shape::Square),
                (Vec2::new(20.0, 160.0), Shape::Star),
            ] {
                commands.spawn(Station { position, shape });
            }
        }
        "build routes" => {
            let find = |shape| {
                scene
                    .stations
                    .iter()
                    .find(|(_, s, _)| s.shape == shape)
                    .unwrap()
                    .0
            };
            scene.network.lines[0].stops = vec![
                find(Shape::Circle),
                find(Shape::Triangle),
                find(Shape::Square),
            ];
            scene.network.lines[2].stops = vec![find(Shape::Triangle), find(Shape::Star)];
            scene.fleet.carriages = 1;
        }
        "trains available" => {
            scenario.source = Some(
                scene
                    .actors
                    .iter()
                    .find(|(_, t, _, _, _, _, _)| t.line == 0)
                    .unwrap()
                    .0,
            );
            scenario.target = Some(
                scene
                    .actors
                    .iter()
                    .find(|(_, t, _, _, _, _, _)| t.line == 2)
                    .unwrap()
                    .0,
            );
        }
        "take carriage stock" => {
            button(&mut scene, SessionAction::AttachCarriage);
            scene.mouse.press(MouseButton::Left);
        }
        "aim carriage at red rail" => point(&mut scene, Vec2::new(-120.0, -90.0)),
        "drop carriage"
        | "release cancelled drag"
        | "drop loaded carriage"
        | "drop loaded locomotive"
        | "drop final locomotive"
        | "drop carriage into stock" => scene.mouse.release(MouseButton::Left),
        "carriage attached and queue seeded" => {
            await_equal!(
                flow,
                scene
                    .actors
                    .get(scenario.source.unwrap())
                    .unwrap()
                    .2
                    .carriages,
                1
            );
            let origin = scene
                .stations
                .iter()
                .find(|(_, s, _)| s.shape == Shape::Circle)
                .unwrap()
                .0;
            scene
                .stations
                .get_mut(origin)
                .unwrap()
                .2
                .passengers
                .extend([Passenger::new(Shape::Square); 12]);
            scene.stats.generated = 12;
        }
        "take locomotive stock to cancel" | "take final locomotive stock" => {
            button(&mut scene, SessionAction::DeployTrain);
            scene.mouse.press(MouseButton::Left);
        }
        "capture blue preview" => {
            point(&mut scene, Vec2::new(20.0, 50.0));
            capture(
                &mut commands,
                "mini-metro-vehicle-drag.png",
                // Inside the preview fill, outside the underlying rail and away
                // from the antialiased border at a 1280×800 viewport.
                screen(&scene, Vec2::new(24.0, 50.0)),
            );
        }
        "cancel preview" => scene.keys.press(KeyCode::Escape),
        "release Escape" => scene.keys.release(KeyCode::Escape),
        "verify cancellation" => {
            await_condition!(flow, scene.drag.drag.is_none());
            await_equal!(flow, *scene.state.get(), GameState::Playing);
            await_equal!(flow, scene.actors.iter().count(), 2);
            await_equal!(flow, scene.usage.locomotives_free, 1);
        }
        "take loaded source carriage" | "take target carriage" => {
            let entity = if stage == "take loaded source carriage" {
                scenario.source.unwrap()
            } else {
                scenario.target.unwrap()
            };
            let (_, _, stock, trail, transform, _, _) = scene.actors.get(entity).unwrap();
            let locomotive = transform.translation.truncate();
            let p = trail
                .pose(
                    31.0,
                    locomotive,
                    transform.rotation.to_euler(EulerRot::XYZ).2,
                )
                .0;
            await_condition!(
                flow,
                stock.carriages == 1
                    && p.distance(locomotive) > 25.0
                    && scene.stations.iter().all(|(_, station, _)| {
                        p.distance(station.position) > 30.0
                            && locomotive.distance(station.position) > 15.0
                    })
            );
            await_condition!(
                flow,
                scene
                    .actors
                    .iter()
                    .all(|(other, _, other_stock, other_trail, t, _, _)| {
                        other == entity
                            || (0..=other_stock.carriages).all(|i| {
                                p.distance(
                                    other_trail
                                        .pose(
                                            i as f32 * 31.0,
                                            t.translation.truncate(),
                                            t.rotation.to_euler(EulerRot::XYZ).2,
                                        )
                                        .0,
                                ) > 24.0
                            })
                    })
            );
            point(&mut scene, p);
            scene.mouse.press(MouseButton::Left);
        }
        "aim carriage at blue rail" => point(&mut scene, Vec2::new(20.0, 40.0)),
        "carriage transfer deferred" => {
            await_condition!(
                flow,
                scene
                    .actors
                    .get(scenario.source.unwrap())
                    .unwrap()
                    .6
                    .is_some()
            );
            await_equal!(
                flow,
                scene
                    .actors
                    .get(scenario.source.unwrap())
                    .unwrap()
                    .2
                    .carriages,
                1
            );
            await_equal!(
                flow,
                scene
                    .actors
                    .get(scenario.target.unwrap())
                    .unwrap()
                    .2
                    .carriages,
                0
            );
        }
        "carriage transferred at station" => {
            let (_, _, stock, _, _, riders, pending) =
                scene.actors.get(scenario.source.unwrap()).unwrap();
            await_equal!(flow, stock.carriages, 0);
            await_equal!(flow, riders.passengers.len(), 6);
            await_condition!(flow, pending.is_none());
            await_equal!(
                flow,
                scene
                    .actors
                    .get(scenario.target.unwrap())
                    .unwrap()
                    .2
                    .carriages,
                1
            );
        }
        "take loaded locomotive" => {
            let p = scene
                .actors
                .get(scenario.source.unwrap())
                .unwrap()
                .4
                .translation
                .truncate();
            point(&mut scene, p);
            scene.mouse.press(MouseButton::Left);
        }
        "aim locomotive at blue rail" => point(&mut scene, Vec2::new(20.0, 30.0)),
        "locomotive transfer deferred" => {
            let (_, train, _, _, _, riders, pending) =
                scene.actors.get(scenario.source.unwrap()).unwrap();
            await_equal!(flow, train.line, 0);
            await_equal!(flow, riders.passengers.len(), 6);
            await_condition!(flow, pending.is_some());
        }
        "locomotive transferred at station" => {
            let (_, train, _, _, transform, riders, pending) =
                scene.actors.get(scenario.source.unwrap()).unwrap();
            await_equal!(flow, train.line, 2);
            await_condition!(flow, riders.passengers.is_empty());
            await_condition!(flow, pending.is_none());
            await_equal!(flow, scene.stats.delivered, 6);
            capture(
                &mut commands,
                "mini-metro-vehicle-transfer.png",
                screen(&scene, transform.translation.truncate()),
            );
        }
        "aim stock at red rail" => point(&mut scene, Vec2::new(220.0, -90.0)),
        "verify full locomotive stock" => {
            await_equal!(flow, scene.actors.iter().count(), 3);
            await_equal!(flow, scene.usage.locomotives_free, 0);
            await_condition!(
                flow,
                scene
                    .actors
                    .iter()
                    .any(|(e, t, _, _, _, _, _)| t.line == 0 && Some(e) != scenario.source)
            );
        }
        "aim carriage at stock" => {
            assert!(
                matches!(scene.drag.drag.map(|d| d.source), Some(mini_metro::presentation::vehicle_input::VehicleSource::Carriage { train, .. }) if Some(train) == scenario.target),
                "Hit test must select the target carriage before returning it to stock"
            );
            button(&mut scene, SessionAction::AttachCarriage);
        }
        "carriage recall deferred" => {
            await_condition!(
                flow,
                scene
                    .actors
                    .get(scenario.target.unwrap())
                    .unwrap()
                    .6
                    .is_some()
            );
            await_equal!(flow, scene.usage.carriages_free, 0);
        }
        "verify returned inventory" => {
            await_equal!(flow, scene.usage.carriages_free, 1);
            await_equal!(
                flow,
                scene
                    .actors
                    .get(scenario.target.unwrap())
                    .unwrap()
                    .2
                    .carriages,
                0
            );
            await_equal!(flow, scenario.captures, 2);
            flow.finish();
        }
        _ => {}
    }
    *scene.frame_time = TimeUpdateStrategy::ManualDuration(tick);
    flow.advance();
    let waiting: usize = scene
        .stations
        .iter()
        .map(|(_, _, q)| q.passengers.len())
        .sum();
    let riding: usize = scene
        .actors
        .iter()
        .map(|(_, _, _, _, _, p, _)| p.passengers.len())
        .sum();
    assert_eq!(
        scene.stats.generated,
        scene.stats.delivered + (waiting + riding) as u64
    );
    assert!(scene.actors.iter().count() <= scene.fleet.locomotives);
    assert!(
        scene
            .actors
            .iter()
            .map(|(_, _, s, _, _, _, _)| s.carriages)
            .sum::<usize>()
            <= scene.fleet.carriages
    );
}

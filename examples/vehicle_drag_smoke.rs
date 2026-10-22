//! Native drags exercise stock placement, cancellation and occupied vehicle transfers.
#[path = "support/artifacts.rs"]
mod artifacts;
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
#[derive(Resource, Default)]
struct Scenario {
    frame: u32,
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
fn main() {
    let mut demand = PassengerDemand::seeded(1);
    demand.enabled = false;
    mini_metro::build_app()
        .insert_state(GameState::Playing)
        .insert_resource(SessionStatus { started: true })
        .insert_resource(Terrain::default())
        .insert_resource(demand)
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1.0 / 60.0,
        )))
        .init_resource::<Scenario>()
        .add_systems(PreUpdate, drive.after(InputSystems))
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
            image
                .clone()
                .try_into_dynamic()
                .unwrap()
                .save(artifacts::path(path))
                .unwrap();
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
    mut scene: Scene,
    mut commands: Commands,
    mut exit: MessageWriter<AppExit>,
) {
    scenario.frame += 1;
    match scenario.frame {
        5 => {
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
        10 => {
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
        20 => {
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
        25 => {
            button(&mut scene, SessionAction::AttachCarriage);
            scene.mouse.press(MouseButton::Left);
        }
        26 => point(&mut scene, Vec2::new(-120.0, -90.0)),
        27 | 63 | 142 | 382 | 652 | 682 => scene.mouse.release(MouseButton::Left),
        35 => {
            assert_eq!(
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
        60 | 650 => {
            button(&mut scene, SessionAction::DeployTrain);
            scene.mouse.press(MouseButton::Left);
        }
        61 => {
            point(&mut scene, Vec2::new(20.0, 50.0));
            capture(
                &mut commands,
                "/tmp/mini-metro-vehicle-drag.png",
                // Inside the preview fill, outside the underlying rail and away
                // from the antialiased border at a 1280×800 viewport.
                screen(&scene, Vec2::new(24.0, 50.0)),
            );
        }
        62 => scene.keys.press(KeyCode::Escape),
        64 => scene.keys.release(KeyCode::Escape),
        70 => {
            assert!(scene.drag.drag.is_none());
            assert_eq!(*scene.state.get(), GameState::Playing);
            assert_eq!(scene.actors.iter().count(), 2);
            assert_eq!(scene.usage.locomotives_free, 1);
        }
        140 | 680 => {
            let entity = if scenario.frame == 140 {
                scenario.source.unwrap()
            } else {
                scenario.target.unwrap()
            };
            let (_, _, _, trail, transform, _, _) = scene.actors.get(entity).unwrap();
            let p = trail
                .pose(
                    31.0,
                    transform.translation.truncate(),
                    transform.rotation.to_euler(EulerRot::XYZ).2,
                )
                .0;
            point(&mut scene, p);
            scene.mouse.press(MouseButton::Left);
        }
        141 => point(&mut scene, Vec2::new(20.0, 40.0)),
        150 => {
            assert!(
                scene
                    .actors
                    .get(scenario.source.unwrap())
                    .unwrap()
                    .6
                    .is_some()
            );
            assert_eq!(
                scene
                    .actors
                    .get(scenario.source.unwrap())
                    .unwrap()
                    .2
                    .carriages,
                1
            );
            assert_eq!(
                scene
                    .actors
                    .get(scenario.target.unwrap())
                    .unwrap()
                    .2
                    .carriages,
                0
            );
        }
        335 => {
            let (_, _, stock, _, _, riders, pending) =
                scene.actors.get(scenario.source.unwrap()).unwrap();
            assert_eq!(stock.carriages, 0);
            assert_eq!(riders.passengers.len(), 6);
            assert!(pending.is_none());
            assert_eq!(
                scene
                    .actors
                    .get(scenario.target.unwrap())
                    .unwrap()
                    .2
                    .carriages,
                1
            );
        }
        380 => {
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
        381 => point(&mut scene, Vec2::new(20.0, 30.0)),
        390 => {
            let (_, train, _, _, _, riders, pending) =
                scene.actors.get(scenario.source.unwrap()).unwrap();
            assert_eq!(train.line, 0);
            assert_eq!(riders.passengers.len(), 6);
            assert!(pending.is_some());
        }
        620 => {
            let (_, train, _, _, transform, riders, pending) =
                scene.actors.get(scenario.source.unwrap()).unwrap();
            assert_eq!(train.line, 2);
            assert!(riders.passengers.is_empty());
            assert!(pending.is_none());
            assert_eq!(scene.stats.delivered, 6);
            capture(
                &mut commands,
                "/tmp/mini-metro-vehicle-transfer.png",
                screen(&scene, transform.translation.truncate()),
            );
        }
        651 => point(&mut scene, Vec2::new(220.0, -90.0)),
        665 => {
            assert_eq!(scene.actors.iter().count(), 3);
            assert_eq!(scene.usage.locomotives_free, 0);
            assert!(
                scene
                    .actors
                    .iter()
                    .any(|(e, t, _, _, _, _, _)| t.line == 0 && Some(e) != scenario.source)
            );
        }
        681 => button(&mut scene, SessionAction::AttachCarriage),
        695 => {
            assert!(
                scene
                    .actors
                    .get(scenario.target.unwrap())
                    .unwrap()
                    .6
                    .is_some()
            );
            assert_eq!(scene.usage.carriages_free, 0);
        }
        850 => {
            assert_eq!(scene.usage.carriages_free, 1);
            assert_eq!(
                scene
                    .actors
                    .get(scenario.target.unwrap())
                    .unwrap()
                    .2
                    .carriages,
                0
            );
            assert_eq!(scenario.captures, 2);
            println!(
                "Verified stock drags, Esc cancellation, loaded carriage/locomotive transfers, next-station unloading, vehicle recoloring and inventory return with no lost riders"
            );
            exit.write(AppExit::Success);
        }
        _ => {}
    }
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
    assert!(scenario.frame < 1000, "Vehicle drag scenario timed out");
}

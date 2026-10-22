//! Native weekly choices, carriage attachment, extra train and fourth-line unlock.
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
        progression::{Upgrade, WEEK_SECONDS, WeeklyProgress},
        simulation::Train,
        state::{GameClock, GameState, SessionStatus},
        stations::{Shape, Station},
        terrain::Terrain,
    },
    presentation::{interaction::UiButton, scene::MapCamera},
};
use std::time::Duration;
#[derive(Resource, Default)]
struct Scenario {
    frame: u32,
    captures: usize,
    frozen: f32,
}
#[derive(SystemParam)]
struct Scene<'w, 's> {
    window: Single<'w, 's, &'static mut Window>,
    camera: Single<'w, 's, (&'static Camera, &'static GlobalTransform), With<MapCamera>>,
    buttons: Query<'w, 's, (&'static UiButton, &'static GlobalTransform)>,
    stations: Query<'w, 's, (Entity, &'static Station, &'static mut StationQueue)>,
    trains: Query<
        'w,
        's,
        (
            &'static Train,
            &'static RollingStock,
            &'static Onboard,
            &'static TrainTrail,
            &'static Transform,
        ),
    >,
    clock: ResMut<'w, GameClock>,
    network: ResMut<'w, Network>,
    weekly: Res<'w, WeeklyProgress>,
    fleet: Res<'w, Fleet>,
    usage: Res<'w, FleetUsage>,
    state: Res<'w, State<GameState>>,
    stats: ResMut<'w, PassengerStats>,
    mouse: ResMut<'w, ButtonInput<MouseButton>>,
    keys: ResMut<'w, ButtonInput<KeyCode>>,
}
fn main() {
    let mut demand = PassengerDemand::seeded(1);
    demand.enabled = false;
    mini_metro::build_app()
        .insert_state(GameState::Playing)
        .insert_resource(SessionStatus { started: true })
        .insert_resource(Terrain::default())
        .insert_resource(demand)
        .insert_resource(WeeklyProgress::seeded(1))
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
fn click(scene: &mut Scene, action: SessionAction) {
    let (_, transform) = scene
        .buttons
        .iter()
        .find(|(b, _)| b.action == action)
        .expect("Visible button");
    let p = transform.translation().truncate();
    point(scene, p);
    scene.mouse.press(MouseButton::Left);
}
fn capture(commands: &mut Commands, path: &'static str, centers: Vec<Vec2>) {
    commands.spawn(Screenshot::primary_window()).observe(
        move |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
            let image = &event.image;
            image
                .clone()
                .try_into_dynamic()
                .unwrap()
                .save(artifacts::path(path))
                .unwrap();
            for center in &centers {
                let mut ink = 0;
                for y in (center.y as u32).saturating_sub(16)
                    ..=(center.y as u32 + 16).min(image.height() - 1)
                {
                    for x in (center.x as u32).saturating_sub(24)
                        ..=(center.x as u32 + 24).min(image.width() - 1)
                    {
                        let c = image.get_color_at(x, y).unwrap().to_srgba();
                        if c.red < 0.4 && c.green < 0.4 && c.blue < 0.4 {
                            ink += 1;
                        }
                    }
                }
                assert!(
                    ink > 5,
                    "Expected visible text or rolling stock at {center:?} in {path}"
                );
            }
            scenario.captures += 1;
        },
    );
}
fn screen(scene: &Scene, p: Vec2) -> Vec2 {
    let (camera, global) = *scene.camera;
    camera.world_to_viewport(global, p.extend(51.0)).unwrap() * scene.window.scale_factor()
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
                (Vec2::new(-220.0, -80.0), Shape::Circle),
                (Vec2::new(100.0, -20.0), Shape::Triangle),
                (Vec2::new(260.0, 150.0), Shape::Square),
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
            let origin = find(Shape::Circle);
            let middle = find(Shape::Triangle);
            let end = find(Shape::Square);
            scene.network.lines[0].stops = vec![origin, middle, end];
            scene
                .stations
                .get_mut(origin)
                .unwrap()
                .2
                .passengers
                .extend([Passenger::new(Shape::Triangle); 12]);
            scene.stats.generated = 12;
        }
        15 => scene.keys.press(KeyCode::Digit4),
        16 => scene.keys.release(KeyCode::Digit4),
        17 => assert_eq!(scene.network.selected, 0, "Locked lines cannot be selected"),
        20 => scene.clock.elapsed = WEEK_SECONDS - 0.001,
        35 => {
            assert_eq!(*scene.state.get(), GameState::Upgrade);
            assert_eq!(scene.fleet.locomotives, 4);
            scenario.frozen = scene.clock.elapsed;
        }
        60 => capture(
            &mut commands,
            "/tmp/mini-metro-weekly.png",
            vec![screen(&scene, Vec2::new(0.0, 130.0))],
        ),
        70 => assert_eq!(scene.clock.elapsed, scenario.frozen),
        80 => {
            let i = scene
                .weekly
                .offers
                .unwrap()
                .iter()
                .position(|u| *u == Upgrade::Carriage)
                .unwrap();
            click(&mut scene, SessionAction::ChooseUpgrade(i));
        }
        81 | 101 | 141 | 281 | 331 => scene.mouse.release(MouseButton::Left),
        95 => {
            assert_eq!(*scene.state.get(), GameState::Playing);
            assert_eq!(scene.usage.carriages_free, 1);
        }
        100 => click(&mut scene, SessionAction::AttachCarriage),
        110 => {
            let (_, stock, onboard, _, _) = scene.trains.single().unwrap();
            assert_eq!(stock.carriages, 1);
            assert_eq!(onboard.capacity, 12);
            assert_eq!(onboard.passengers.len(), 12);
        }
        140 => click(&mut scene, SessionAction::DeployTrain),
        155 => assert_eq!(scene.trains.iter().count(), 2),
        200 => {
            let (_, _, onboard, trail, transform) = scene
                .trains
                .iter()
                .find(|(_, s, _, _, _)| s.carriages == 1)
                .unwrap();
            assert_eq!(onboard.passengers.len(), 12);
            let angle = transform.rotation.to_euler(EulerRot::XYZ).2;
            let carriage = trail.pose(31.0, transform.translation.truncate(), angle).0;
            assert!(carriage.distance(transform.translation.truncate()) > 25.0);
            capture(
                &mut commands,
                "/tmp/mini-metro-carriage.png",
                vec![
                    screen(&scene, transform.translation.truncate()),
                    screen(&scene, carriage),
                ],
            );
        }
        230 => scene.clock.elapsed = WEEK_SECONDS * 2.0 - 0.001,
        280 => {
            assert_eq!(scene.fleet.locomotives, 5);
            let i = scene
                .weekly
                .offers
                .unwrap()
                .iter()
                .position(|u| *u == Upgrade::Line)
                .unwrap();
            click(&mut scene, SessionAction::ChooseUpgrade(i));
        }
        290 => assert_eq!(scene.network.unlocked, 4),
        300 => {
            scene.keys.press(KeyCode::Digit4);
            point(&mut scene, Vec2::new(-220.0, -80.0));
            scene.mouse.press(MouseButton::Left);
        }
        301 => {
            scene.keys.release(KeyCode::Digit4);
            point(&mut scene, Vec2::new(260.0, 150.0));
        }
        302 => scene.mouse.release(MouseButton::Left),
        320 => {
            assert_eq!(scene.network.selected, 3);
            assert_eq!(scene.network.lines[3].stops.len(), 2);
            assert!(scene.trains.iter().any(|(t, _, _, _, _)| t.line == 3));
            assert_eq!(scene.trains.iter().count(), 3);
        }
        330 => click(&mut scene, SessionAction::RecallTrain),
        345 => {
            assert!(!scene.trains.iter().any(|(t, _, _, _, _)| t.line == 3));
            assert_eq!(scene.usage.locomotives_free, 3);
            assert_eq!(scenario.captures, 2);
            println!(
                "Verified weekly modal and choice clicks, frozen time, 12-seat carriage with visible following body, extra train, fourth-line drawing and safe vehicle recall"
            );
            exit.write(AppExit::Success);
        }
        _ => {}
    }
    assert!(scenario.frame < 600, "Weekly native scenario timed out");
}

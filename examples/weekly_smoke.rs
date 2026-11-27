//! Native weekly choices, carriage attachment, extra train and fourth-line unlock.
use crate::artifacts;
use crate::scenario;
use bevy::{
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
const INTERACTION_STEP: Duration = Duration::from_millis(100);
#[derive(Resource, Default)]
struct Scenario {
    captures: usize,
    frozen: f64,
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
    real: Res<'w, Time<Real>>,
    step: ResMut<'w, TimeUpdateStrategy>,
    network: ResMut<'w, Network>,
    weekly: Res<'w, WeeklyProgress>,
    fleet: Res<'w, Fleet>,
    usage: Res<'w, FleetUsage>,
    state: Res<'w, State<GameState>>,
    stats: ResMut<'w, PassengerStats>,
    mouse: ResMut<'w, ButtonInput<MouseButton>>,
    keys: ResMut<'w, ButtonInput<KeyCode>>,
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
        .insert_resource(WeeklyProgress::seeded(1))
        .insert_resource(TimeUpdateStrategy::ManualDuration(INTERACTION_STEP))
        .insert_resource(Time::<Virtual>::from_max_delta(Duration::from_secs(1)))
        .init_resource::<Scenario>()
        .add_systems(
            PreUpdate,
            drive.after(InputSystems).run_if(scenario::observing_media),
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
fn button_point(scene: &Scene, action: SessionAction, offset: Vec2) -> Vec2 {
    let (button, transform) = scene
        .buttons
        .iter()
        .find(|(b, _)| b.action == action)
        .expect("Visible button");
    transform
        .transform_point((button.size * offset).extend(0.))
        .truncate()
}
fn click(scene: &mut Scene, action: SessionAction) {
    point(scene, button_point(scene, action, Vec2::ZERO));
    scene.mouse.press(MouseButton::Left);
}
fn capture(commands: &mut Commands, path: &'static str, centers: Vec<Vec2>) {
    commands.spawn(Screenshot::primary_window()).observe(
        move |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
            let image = &event.image;
            artifacts::save(image, path);
            for center in &centers {
                let mut ink = 0;
                for y in (center.y as u32).saturating_sub(16)
                    ..=(center.y as u32 + 16).min(image.height() - 1)
                {
                    for x in (center.x as u32).saturating_sub(24)
                        ..=(center.x as u32 + 24).min(image.width() - 1)
                    {
                        let c = image.get_color_at(x, y).unwrap().to_srgba();
                        if (c.red < 0.4 && c.green < 0.4 && c.blue < 0.4)
                            || c.red.max(c.green).max(c.blue) - c.red.min(c.green).min(c.blue)
                                > 0.35
                        {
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
    mut flow: ResMut<scenario::Flow>,
    mut scene: Scene,
    mut commands: Commands,
) {
    scene.window.bypass_change_detection().focused = true;
    let stage = flow.step(&[
        "create city",
        "build route",
        "press locked line",
        "release locked line",
        "verify locked line",
        "reach first week",
        "weekly modal applied",
        "capture weekly modal",
        "verify frozen clock",
        "acknowledge locomotive 1",
        "release receipt 1",
        "choose carriage",
        "release carriage choice",
        "carriage stock available",
        "attach carriage",
        "release attach",
        "carriage attached",
        "queue riders at origin",
        "carriage loaded",
        "deploy second train",
        "release deploy",
        "second train available",
        "capture following carriage",
        "reach second week",
        "acknowledge locomotive 2",
        "release receipt 2",
        "choose fourth line",
        "release line choice",
        "fourth line available",
        "begin fourth route",
        "extend fourth route",
        "commit fourth route",
        "fourth route applied",
        "recall fourth train",
        "release recall",
        "verify recalled inventory",
    ]);
    if !match stage {
        "build route" => {
            scene.stations.iter().count() == 3
                && scene
                    .stations
                    .iter()
                    .any(|(_, s, _)| s.position == Vec2::new(-220.0, -80.0))
        }
        "weekly modal applied" => {
            *scene.state.get() == GameState::Upgrade && scene.weekly.offers.is_some()
        }
        "choose carriage" => {
            scene
                .weekly
                .offers
                .is_some_and(|o| o.contains(&Upgrade::Carriage))
                && scene
                    .buttons
                    .iter()
                    .any(|(b, _)| matches!(b.action, SessionAction::ChooseUpgrade(_)))
        }
        "carriage stock available" => {
            *scene.state.get() == GameState::Playing && scene.usage.carriages_free == 1
        }
        "carriage loaded" => scene
            .trains
            .iter()
            .any(|(_, s, o, _, _)| s.carriages == 1 && o.passengers.len() == 12),
        "second train available" => scene.trains.iter().count() == 2,
        "capture following carriage" => scene.trains.iter().any(|(_, s, o, trail, t)| {
            s.carriages == 1
                && o.passengers.len() == 12
                && trail
                    .pose(
                        31.0,
                        t.translation.truncate(),
                        t.rotation.to_euler(EulerRot::XYZ).2,
                    )
                    .0
                    .distance(t.translation.truncate())
                    > 25.0
        }),
        "choose fourth line" => {
            *scene.state.get() == GameState::Upgrade
                && scene
                    .weekly
                    .offers
                    .is_some_and(|o| o.contains(&Upgrade::Line))
        }
        "fourth line available" => {
            scene.network.unlocked == 4 && *scene.state.get() == GameState::Playing
        }
        "fourth route applied" => {
            scene.network.lines[3].stops.len() == 2
                && scene.trains.iter().any(|(t, _, _, _, _)| t.line == 3)
        }
        "verify recalled inventory" => {
            !scene.trains.iter().any(|(t, _, _, _, _)| t.line == 3)
                && scene.usage.locomotives_free == 3
                && scenario.captures == 2
        }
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
                (Vec2::new(-220.0, -80.0), Shape::Circle),
                (Vec2::new(100.0, -20.0), Shape::Triangle),
                (Vec2::new(260.0, 150.0), Shape::Square),
            ] {
                commands.spawn(Station { position, shape });
            }
        }
        "build route" => {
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
        }
        "press locked line" => scene.keys.press(KeyCode::Digit4),
        "acknowledge locomotive 1" | "acknowledge locomotive 2" => {
            await_scene_click!(flow, scene, SessionAction::AcknowledgeLocomotive);
        }
        "release receipt 1" | "release receipt 2" => scene.mouse.release(MouseButton::Left),
        "release locked line" => scene.keys.release(KeyCode::Digit4),
        "verify locked line" => {
            await_equal!(
                flow,
                scene.network.selected,
                0,
                "Locked lines cannot be selected"
            )
        }
        "reach first week" => scene.clock.elapsed = WEEK_SECONDS - 0.001,
        "weekly modal applied" => {
            await_equal!(flow, *scene.state.get(), GameState::Upgrade);
            await_equal!(flow, scene.fleet.locomotives, 4);
            scenario.frozen = scene.clock.elapsed;
        }
        "capture weekly modal" => {
            await_condition!(
                flow,
                scene
                    .buttons
                    .iter()
                    .any(|(button, _)| button.action == SessionAction::AcknowledgeLocomotive)
            );
            let badge = button_point(&scene, SessionAction::AcknowledgeLocomotive, Vec2::Y * 0.25);
            capture(
                &mut commands,
                "mini-metro-weekly.png",
                vec![screen(&scene, badge)],
            );
        }
        "verify frozen clock" => {
            assert_eq!(scene.clock.elapsed, scenario.frozen);
            await_equal!(flow, scenario.captures, 1);
            if !flow.observe_for(scene.real.delta(), Duration::from_secs(1)) {
                return;
            }
        }
        "choose carriage" => {
            let i = scene
                .weekly
                .offers
                .unwrap()
                .iter()
                .position(|u| *u == Upgrade::Carriage)
                .unwrap();
            await_scene_click!(flow, scene, SessionAction::ChooseUpgrade(i));
        }
        "release carriage choice"
        | "release attach"
        | "release deploy"
        | "release line choice"
        | "release recall" => scene.mouse.release(MouseButton::Left),
        "carriage stock available" => {
            await_equal!(flow, *scene.state.get(), GameState::Playing);
            await_equal!(flow, scene.usage.carriages_free, 1);
        }
        "attach carriage" => await_scene_click!(flow, scene, SessionAction::AttachCarriage),
        "carriage attached" => {
            let Ok((_, stock, onboard, _, _)) = scene.trains.single() else {
                return;
            };
            await_equal!(flow, stock.carriages, 1);
            assert_eq!(onboard.capacity, 12);
        }
        "queue riders at origin" => {
            let origin = scene
                .stations
                .iter()
                .find(|(_, station, _)| station.position == Vec2::new(-220.0, -80.0))
                .map(|(id, _, _)| id)
                .unwrap();
            assert!(scene.trains.single().unwrap().2.passengers.is_empty());
            scene
                .stations
                .get_mut(origin)
                .unwrap()
                .2
                .passengers
                .extend([Passenger::new(Shape::Triangle); 12]);
            scene.stats.generated = 12;
            // Run the fixed simulation through the return trip without rendering every tick.
            *scene.step = TimeUpdateStrategy::ManualDuration(Duration::from_secs(1));
        }
        "carriage loaded" => {
            let (_, stock, onboard, _, _) = scene.trains.single().unwrap();
            await_equal!(flow, stock.carriages, 1);
            await_equal!(flow, onboard.capacity, 12);
            await_equal!(flow, onboard.passengers.len(), 12);
            *scene.step = TimeUpdateStrategy::ManualDuration(INTERACTION_STEP);
        }
        "deploy second train" => await_scene_click!(flow, scene, SessionAction::DeployTrain),
        "second train available" => await_equal!(flow, scene.trains.iter().count(), 2),
        "capture following carriage" => {
            let (_, _, onboard, trail, transform) = scene
                .trains
                .iter()
                .find(|(_, s, _, _, _)| s.carriages == 1)
                .unwrap();
            await_equal!(flow, onboard.passengers.len(), 12);
            let angle = transform.rotation.to_euler(EulerRot::XYZ).2;
            let carriage = trail.pose(31.0, transform.translation.truncate(), angle).0;
            await_condition!(
                flow,
                carriage.distance(transform.translation.truncate()) > 25.0
            );
            capture(
                &mut commands,
                "mini-metro-carriage.png",
                vec![
                    screen(&scene, transform.translation.truncate()),
                    screen(&scene, carriage),
                ],
            );
        }
        "reach second week" => {
            await_equal!(flow, scenario.captures, 2);
            scene.clock.elapsed = WEEK_SECONDS * 2.0 - 0.001;
        }
        "choose fourth line" => {
            await_equal!(flow, scene.fleet.locomotives, 5);
            let i = scene
                .weekly
                .offers
                .unwrap()
                .iter()
                .position(|u| *u == Upgrade::Line)
                .unwrap();
            await_scene_click!(flow, scene, SessionAction::ChooseUpgrade(i));
        }
        "fourth line available" => await_equal!(flow, scene.network.unlocked, 4),
        "begin fourth route" => {
            scene.keys.press(KeyCode::Digit4);
            point(&mut scene, Vec2::new(-220.0, -80.0));
            scene.mouse.press(MouseButton::Left);
        }
        "extend fourth route" => {
            scene.keys.release(KeyCode::Digit4);
            point(&mut scene, Vec2::new(260.0, 150.0));
        }
        "commit fourth route" => scene.mouse.release(MouseButton::Left),
        "fourth route applied" => {
            await_equal!(flow, scene.network.selected, 3);
            await_equal!(flow, scene.network.lines[3].stops.len(), 2);
            await_condition!(flow, scene.trains.iter().any(|(t, _, _, _, _)| t.line == 3));
            await_equal!(flow, scene.trains.iter().count(), 3);
        }
        "recall fourth train" => await_scene_click!(flow, scene, SessionAction::RecallTrain),
        "verify recalled inventory" => {
            await_condition!(
                flow,
                !scene.trains.iter().any(|(t, _, _, _, _)| t.line == 3)
            );
            await_equal!(flow, scene.usage.locomotives_free, 3);
            await_equal!(flow, scenario.captures, 2);
            return flow.finish();
        }
        _ => {}
    }
    flow.advance();
}

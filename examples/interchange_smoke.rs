//! Native gallery, weekly integration choice, drag installation and live shape change.
use crate::artifacts;
use crate::scenario;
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
        interchanges::{InstallInterchange, Interchange, InterchangeStock, InterchangeUsage},
        passengers::{Passenger, PassengerDemand, PassengerStats, StationQueue},
        progression::{Upgrade, WEEK_SECONDS, WeeklyProgress},
        state::{GameClock, GameState, Overcrowding, SessionStatus},
        stations::{Shape, Station},
        terrain::Terrain,
    },
    presentation::{interaction::UiButton, scene::MapCamera},
};
use std::time::Duration;
#[derive(Resource, Default)]
struct Scenario {
    captures: usize,
    origin: Option<Entity>,
    extra: Option<Entity>,
}
#[derive(SystemParam)]
struct Scene<'w, 's> {
    window: Single<'w, 's, &'static mut Window>,
    camera: Single<'w, 's, (&'static Camera, &'static GlobalTransform), With<MapCamera>>,
    buttons: Query<'w, 's, (&'static UiButton, &'static GlobalTransform)>,
    stations: Query<
        'w,
        's,
        (
            Entity,
            &'static mut Station,
            &'static mut StationQueue,
            &'static mut Overcrowding,
        ),
    >,
    visuals: Query<'w, 's, &'static Transform, With<Station>>,
    installed: Query<'w, 's, Entity, With<Interchange>>,
    clock: ResMut<'w, GameClock>,
    weekly: Res<'w, WeeklyProgress>,
    stock: Res<'w, InterchangeStock>,
    usage: Res<'w, InterchangeUsage>,
    state: Res<'w, State<GameState>>,
    stats: ResMut<'w, PassengerStats>,
    mouse: ResMut<'w, ButtonInput<MouseButton>>,
}
pub fn scenario_main() {
    let mut demand = PassengerDemand::seeded(6);
    demand.enabled = false;
    mini_metro::build_app()
        .add_plugins(scenario::SupportPlugin)
        .insert_state(GameState::Playing)
        .insert_resource(SessionStatus { started: true })
        .insert_resource(Terrain::default())
        .insert_resource(demand)
        .insert_resource(WeeklyProgress::seeded(6))
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1.0 / 60.0,
        )))
        .init_resource::<Scenario>()
        .add_systems(PreUpdate, drive.after(InputSystems).run_if(scenario::ready))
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
    let p = scene
        .buttons
        .iter()
        .find(|(b, _)| b.action == action)
        .expect("Visible button")
        .1
        .translation()
        .truncate();
    point(scene, p);
    scene.mouse.press(MouseButton::Left);
}
fn screen(scene: &Scene, p: Vec2) -> Vec2 {
    let (camera, global) = *scene.camera;
    camera.world_to_viewport(global, p.extend(5.0)).unwrap() * scene.window.scale_factor()
}
fn capture(
    commands: &mut Commands,
    path: &'static str,
    centers: Vec<Vec2>,
    probes: Vec<(Vec2, bool)>,
) {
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
                for y in center.y as u32 - 20..center.y as u32 + 20 {
                    for x in center.x as u32 - 20..center.x as u32 + 20 {
                        let c = image.get_color_at(x, y).unwrap().to_srgba();
                        if c.red < 0.4 && c.green < 0.4 && c.blue < 0.4 {
                            ink += 1;
                        }
                    }
                }
                assert!(ink > 15, "Missing station glyph at {center:?}");
            }
            for (p, dark) in &probes {
                let c = image
                    .get_color_at(p.x as u32, p.y as u32)
                    .unwrap()
                    .to_srgba();
                if *dark {
                    assert!(
                        c.red < 0.45 && c.green < 0.45 && c.blue < 0.45,
                        "Expected enlarged station or original circle outline"
                    );
                } else {
                    assert!(
                        c.red > 0.9 && c.green > 0.9 && c.blue > 0.9,
                        "Old circle outline should disappear after shape change"
                    );
                }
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
        "configure city",
        "apply fixture change",
        "capture special shapes",
        "advance game clock",
        "acknowledge locomotive 1",
        "release receipt 1",
        "apply ChooseUpgrade",
        "release Left",
        "verify passengers",
        "apply PlaceInterchange",
        "aim pointer",
        "release Left (2)",
        "verify state",
        "apply fixture change (2)",
        "capture interchange",
        "apply fixture change (3)",
        "capture shape change",
        "verify passengers (2)",
    ]);

    let origin = Vec2::new(-360.0, 120.0);
    let extra = Vec2::new(0.0, 260.0);
    match stage {
        "configure city" => {
            for (e, _, _, _) in &scene.stations {
                commands.entity(e).despawn();
            }
            for (i, shape) in Shape::ALL.into_iter().enumerate() {
                let position = Vec2::new(
                    -360.0 + (i % 5) as f32 * 180.0,
                    if i < 5 { 120.0 } else { -80.0 },
                );
                commands.spawn(Station { shape, position });
            }
            commands.spawn(Station {
                shape: Shape::Circle,
                position: extra,
            });
        }
        "apply fixture change" => {
            let ids: Vec<_> = scene
                .stations
                .iter()
                .map(|(e, s, _, _)| (e, s.shape, s.position))
                .collect();
            for (e, shape, p) in ids {
                if p == origin {
                    scenario.origin = Some(e);
                }
                if p == extra {
                    scenario.extra = Some(e);
                    continue;
                }
                let index = Shape::ALL.iter().position(|s| *s == shape).unwrap();
                let destination = Shape::ALL[(index + 1) % Shape::ALL.len()];
                scene
                    .stations
                    .get_mut(e)
                    .unwrap()
                    .2
                    .passengers
                    .push_back(Passenger::new(destination));
            }
            scene.stats.generated = 10;
        }
        "capture special shapes" => {
            await_condition!(flow, scene.visuals.iter().all(|t| t.scale.x >= 0.999));
            await_equal!(flow, scene.stations.iter().count(), 11);
            let centers = scene
                .stations
                .iter()
                .map(|(_, s, _, _)| screen(&scene, s.position))
                .collect();
            capture(
                &mut commands,
                "/tmp/mini-metro-special-shapes.png",
                centers,
                vec![(screen(&scene, extra + Vec2::new(13.0, 0.0)), true)],
            );
        }
        "acknowledge locomotive 1" => {
            await_scene_click!(flow, scene, SessionAction::AcknowledgeLocomotive);
        }
        "release receipt 1" => scene.mouse.release(MouseButton::Left),
        "advance game clock" => scene.clock.elapsed = WEEK_SECONDS - 0.001,
        "apply ChooseUpgrade" => {
            await_equal!(flow, *scene.state.get(), GameState::Upgrade);
            let i = scene
                .weekly
                .offers
                .unwrap()
                .iter()
                .position(|u| *u == Upgrade::Interchange)
                .unwrap();
            await_scene_click!(flow, scene, SessionAction::ChooseUpgrade(i));
        }
        "release Left" | "release Left (2)" => scene.mouse.release(MouseButton::Left),
        "verify passengers" => {
            await_equal!(flow, scene.stock.total, 1);
            await_equal!(flow, scene.usage.free, 1);
            let (_, _, mut queue, mut pressure) =
                scene.stations.get_mut(scenario.origin.unwrap()).unwrap();
            queue
                .passengers
                .extend([Passenger::new(Shape::Triangle); 9]);
            pressure.seconds = 8.0;
            scene.stats.generated += 9;
        }
        "apply PlaceInterchange" => {
            await_scene_click!(flow, scene, SessionAction::PlaceInterchange)
        }
        "aim pointer" => point(&mut scene, origin),
        "verify state" => {
            await_condition!(flow, scene.installed.contains(scenario.origin.unwrap()));
            await_equal!(flow, scene.usage.free, 0);
            await_equal!(
                flow,
                scene
                    .stations
                    .get(scenario.origin.unwrap())
                    .unwrap()
                    .2
                    .capacity,
                18
            );
        }
        "apply fixture change (2)" => {
            let other = scene
                .stations
                .iter()
                .find(|(_, s, _, _)| s.shape == Shape::Triangle)
                .unwrap()
                .0;
            commands.write_message(InstallInterchange(other));
            commands.write_message(InstallInterchange(scenario.origin.unwrap()));
        }
        "capture interchange" => {
            await_equal!(flow, scene.installed.iter().count(), 1);
            let (_, _, queue, pressure) = scene.stations.get(scenario.origin.unwrap()).unwrap();
            await_equal!(flow, queue.passengers.len(), 10);
            await_condition!(flow, pressure.seconds < 8.0);
            capture(
                &mut commands,
                "/tmp/mini-metro-interchange.png",
                vec![screen(&scene, origin)],
                vec![(screen(&scene, origin + Vec2::new(20.0, 0.0)), true)],
            );
        }
        "apply fixture change (3)" => {
            scene
                .stations
                .get_mut(scenario.extra.unwrap())
                .unwrap()
                .1
                .shape = Shape::Triangle
        }
        "capture shape change" => capture(
            &mut commands,
            "/tmp/mini-metro-shape-change.png",
            vec![screen(&scene, extra)],
            vec![(screen(&scene, extra + Vec2::new(13.0, 0.0)), false)],
        ),
        "verify passengers (2)" => {
            await_equal!(flow, scenario.captures, 3);
            await_equal!(
                flow,
                scene
                    .stations
                    .get(scenario.origin.unwrap())
                    .unwrap()
                    .2
                    .passengers
                    .len(),
                10
            );
            println!(
                "Verified ten vector station/passenger shapes, live shape refresh, weekly integration grant, native drag installation, 18-place capacity and one-time stock consumption"
            );
            exit.write(AppExit::Success);
        }
        _ => return,
    }
    flow.advance();
}

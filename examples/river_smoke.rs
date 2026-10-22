//! Actual pointer edits exercise tunnel rejection, ghost reservations and reuse.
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
    game::{
        network::Network,
        passengers::PassengerDemand,
        simulation::Train,
        state::GameState,
        stations::{Shape, Station},
        terrain::{River, Terrain, TunnelBudget, TunnelUsage},
    },
    presentation::{input::PointerState, scene::MapCamera},
};
use std::time::Duration;
#[derive(Resource, Default)]
struct Scenario {
    frame: u32,
    captures: usize,
}
#[derive(SystemParam)]
struct Scene<'w, 's> {
    window: Single<'w, 's, &'static mut Window>,
    camera: Single<'w, 's, (&'static Camera, &'static GlobalTransform), With<MapCamera>>,
    stations: Query<'w, 's, Entity, With<Station>>,
    trains: Query<'w, 's, &'static Train>,
    network: Res<'w, Network>,
    usage: Res<'w, TunnelUsage>,
    pointer: Res<'w, PointerState>,
    keys: ResMut<'w, ButtonInput<KeyCode>>,
    mouse: ResMut<'w, ButtonInput<MouseButton>>,
}
fn main() {
    let mut demand = PassengerDemand::seeded(42);
    demand.enabled = false;
    mini_metro::build_app()
        .insert_state(GameState::Playing)
        .insert_resource(demand)
        .insert_resource(Terrain {
            river: Some(River {
                centers: vec![Vec2::new(-6000.0, 0.0), Vec2::new(6000.0, 0.0)],
                half_width: 15.0,
                ..default()
            }),
        })
        .insert_resource(TunnelBudget { total: 1 })
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1.0 / 60.0,
        )))
        .init_resource::<Scenario>()
        .add_systems(PreUpdate, drive.after(InputSystems))
        .run();
}
fn move_pointer(scene: &mut Scene, p: Vec2) {
    let (camera, global) = *scene.camera;
    let cursor = camera.world_to_viewport(global, p.extend(0.0)).unwrap();
    let window = scene.window.bypass_change_detection();
    window.focused = true;
    window.set_cursor_position(Some(cursor));
}
fn drive(
    mut scenario: ResMut<Scenario>,
    mut scene: Scene,
    mut commands: Commands,
    mut exit: MessageWriter<AppExit>,
) {
    scenario.frame += 1;
    let from = Vec2::new(-100.0, -100.0);
    let to = Vec2::new(100.0, 100.0);
    match scenario.frame {
        5 => {
            for e in &scene.stations {
                commands.entity(e).despawn();
            }
            for (position, shape) in [
                (from, Shape::Circle),
                (to, Shape::Triangle),
                (Vec2::new(-300.0, 140.0), Shape::Square),
            ] {
                commands.spawn(Station { position, shape });
            }
        }
        20 | 40 | 70 | 86 | 350 => {
            scene.keys.press(if scenario.frame == 20 {
                KeyCode::Digit1
            } else {
                KeyCode::Digit2
            });
            move_pointer(&mut scene, from);
            scene.mouse.press(MouseButton::Left);
        }
        21 | 41 | 71 | 87 | 351 => {
            scene.keys.release(KeyCode::Digit1);
            scene.keys.release(KeyCode::Digit2);
            move_pointer(&mut scene, to);
        }
        22 | 42 | 74 | 88 | 352 => scene.mouse.release(MouseButton::Left),
        30 => {
            assert_eq!(scene.network.lines[0].stops.len(), 2);
            assert_eq!((scene.usage.used, scene.usage.available), (1, 0));
        }
        50 => {
            assert!(scene.network.lines[1].stops.is_empty());
            assert_eq!(scene.network.lines[0].stops.len(), 2);
            assert!(scene.pointer.error.is_some());
        }
        72 => {
            assert!(scene.pointer.error.is_some());
            let (camera, global) = *scene.camera;
            let scale = scene.window.scale_factor();
            let water = camera
                .world_to_viewport(global, Vec3::new(350.0, 0.0, 0.0))
                .unwrap()
                * scale;
            let portal = camera
                .world_to_viewport(global, Vec3::new(-14.0, -14.0, 2.0))
                .unwrap()
                * scale;
            commands.spawn(Screenshot::primary_window()).observe(
                move |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
                    let image = &event.image;
                    image
                        .clone()
                        .try_into_dynamic()
                        .unwrap()
                        .save(artifacts::path("/tmp/mini-metro-river.png"))
                        .unwrap();
                    let color = image
                        .get_color_at(water.x as u32, water.y as u32)
                        .unwrap()
                        .to_srgba();
                    assert!(
                        color.blue > color.red + 0.1 && color.green > color.red + 0.08,
                        "Expected the visible river"
                    );
                    let mut dark = 0;
                    for y in portal.y as u32 - 7..portal.y as u32 + 7 {
                        for x in portal.x as u32 - 7..portal.x as u32 + 7 {
                            let c = image.get_color_at(x, y).unwrap().to_srgba();
                            if c.red < 0.4 && c.green < 0.45 && c.blue < 0.45 {
                                dark += 1;
                            }
                        }
                    }
                    assert!(dark > 5, "Expected a visible tunnel portal");
                    scenario.captures += 1;
                },
            );
        }
        80 => {
            scene.keys.press(KeyCode::Digit1);
            scene.keys.press(KeyCode::Backspace);
        }
        81 => {
            scene.keys.release(KeyCode::Digit1);
            scene.keys.release(KeyCode::Backspace);
        }
        85 => {
            assert!(scene.network.lines[0].stops.is_empty());
            assert_eq!(scene.usage.used, 1);
            assert_eq!(scene.trains.iter().count(), 1);
        }
        95 => {
            assert!(scene.network.lines[1].stops.is_empty());
            assert!(scene.pointer.error.is_some());
        }
        340 => {
            assert_eq!(scene.usage.used, 0);
            assert_eq!(scene.usage.available, 1);
            assert_eq!(scene.trains.iter().count(), 0);
        }
        380 => {
            assert_eq!(scene.network.lines[1].stops.len(), 2);
            assert!(scene.pointer.error.is_none());
            assert_eq!(scene.usage.used, 1);
            assert_eq!(scenario.captures, 1);
            println!(
                "Verified river pixels and tunnel portals; rejected over-budget drags, retained occupied crossing and reused tunnel only after train retirement"
            );
            exit.write(AppExit::Success);
        }
        _ => {}
    }
    assert!(scenario.frame < 600, "River scenario timed out");
}

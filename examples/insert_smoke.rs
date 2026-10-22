//! Rail-drag insertion, occupied paths, tunnel rejection, cancellation and loops.
#[path = "support/artifacts.rs"]
mod artifacts;
use bevy::{
    app::AppExit,
    input::InputSystems,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
    time::TimeUpdateStrategy,
};
use mini_metro::{
    application::settings::AudioSettings,
    game::{
        geometry::TrackPath,
        network::Network,
        passengers::{Onboard, Passenger, PassengerDemand, PassengerStats, StationQueue},
        simulation::{RailLeg, Train},
        state::GameState,
        stations::{Shape, Station},
        terrain::{River, Terrain, TunnelBudget},
    },
    presentation::{input::PointerState, scene::MapCamera},
};
use std::time::Duration;
#[derive(Resource, Default)]
struct Scenario {
    frame: u32,
    ids: Vec<Entity>,
    train: Option<Entity>,
    captures: usize,
}
fn main() {
    mini_metro::build_app()
        .insert_state(GameState::Playing)
        .insert_resource(AudioSettings {
            enabled: false,
            ..default()
        })
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            0.05,
        )))
        .init_resource::<Scenario>()
        .add_systems(PreUpdate, drive.after(InputSystems))
        .run();
}
fn point(world: &mut World, position: Option<Vec2>) {
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
    let (camera, transform) = cameras.single(world).unwrap();
    let cursor = position.map(|position| {
        camera
            .world_to_viewport(transform, position.extend(0.))
            .unwrap()
    });
    let mut windows = world.query::<&mut Window>();
    let mut window = windows.single_mut(world).unwrap();
    let window = window.bypass_change_detection();
    window.focused = true;
    window.set_cursor_position(cursor);
}
fn press(world: &mut World, position: Vec2) {
    point(world, Some(position));
    world
        .resource_mut::<ButtonInput<MouseButton>>()
        .press(MouseButton::Left);
}
fn at(world: &mut World, index: usize) {
    let station = world.resource::<Scenario>().ids[index];
    point(world, Some(world.get::<Station>(station).unwrap().position));
}
fn rail(world: &mut World, from: usize, to: usize) -> Vec2 {
    let ids = &world.resource::<Scenario>().ids;
    let path = TrackPath::between(
        world.get::<Station>(ids[from]).unwrap().position,
        world.get::<Station>(ids[to]).unwrap().position,
    );
    path.sample(path.length * 0.45).0
}
fn conserved(world: &mut World) {
    let queued: usize = world
        .query::<&StationQueue>()
        .iter(world)
        .map(|queue| queue.passengers.len())
        .sum();
    let riding: usize = world
        .query::<&Onboard>()
        .iter(world)
        .map(|onboard| onboard.passengers.len())
        .sum();
    let stats = world.resource::<PassengerStats>();
    assert_eq!(stats.generated, stats.delivered + (queued + riding) as u64);
}
fn drive(world: &mut World) {
    world.resource_mut::<Scenario>().frame += 1;
    let frame = world.resource::<Scenario>().frame;
    if frame > 20 {
        conserved(world);
    }
    if matches!(frame, 52 | 73 | 83 | 92 | 112 | 132) {
        world
            .resource_mut::<ButtonInput<MouseButton>>()
            .release(MouseButton::Left);
    }
    match frame {
        20 => {
            world.resource_mut::<PassengerDemand>().enabled = false;
            let mut old = world.query_filtered::<Entity, Or<(With<Station>, With<Train>)>>();
            let entities = old.iter(world).collect::<Vec<_>>();
            for entity in entities {
                world.despawn(entity);
            }
            *world.resource_mut::<Network>() = default();
            *world.resource_mut::<Terrain>() = Terrain {
                river: Some(River {
                    centers: vec![Vec2::new(-1000., -30.), Vec2::new(1000., -30.)],
                    half_width: 15.,
                    ..default()
                }),
            };
            world.resource_mut::<TunnelBudget>().total = 1;
            let ids = [
                (Shape::Circle, Vec2::new(-220., 70.)),
                (Shape::Triangle, Vec2::new(0., -150.)),
                (Shape::Square, Vec2::new(220., 70.)),
                (Shape::Star, Vec2::new(0., 170.)),
            ]
            .map(|(shape, position)| world.spawn(Station { shape, position }).id());
            world.resource_mut::<Scenario>().ids = ids.to_vec();
            world.resource_mut::<Network>().lines[0].stops = vec![ids[0], ids[2]];
            world
                .get_mut::<StationQueue>(ids[0])
                .unwrap()
                .passengers
                .extend([Passenger::new(Shape::Square); 8]);
            world
                .get_mut::<StationQueue>(ids[0])
                .unwrap()
                .passengers
                .push_back(Passenger::new(Shape::Triangle));
            world.resource_mut::<PassengerStats>().generated = 9;
        }
        40 => {
            let mut trains = world.query_filtered::<Entity, With<Train>>();
            let train = trains.single(world).unwrap();
            assert_eq!(world.get::<Onboard>(train).unwrap().passengers.len(), 6);
            world.resource_mut::<Scenario>().train = Some(train);
        }
        50 | 70 | 110 => press(world, Vec2::new(0., 70.)),
        51 | 71 => at(world, 1),
        52 => {
            assert_eq!(world.resource::<Network>().lines[0].stops.len(), 2);
            assert!(world.resource::<PointerState>().error.is_some());
        }
        60 => {
            world.resource_mut::<TunnelBudget>().total = 2;
        }
        72 => {
            assert!(world.resource::<PointerState>().error.is_none());
            assert!(world.resource::<PointerState>().draft.is_some());
            world.spawn(Screenshot::primary_window()).observe(
                |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
                    event
                        .image
                        .clone()
                        .try_into_dynamic()
                        .unwrap()
                        .save(artifacts::path("/tmp/mini-metro-insert-preview.png"))
                        .unwrap();
                    scenario.captures += 1;
                },
            );
        }
        75 => {
            let ids = &world.resource::<Scenario>().ids;
            assert_eq!(world.resource::<Network>().lines[0].stops, ids[..3]);
            let train = world.resource::<Scenario>().train.unwrap();
            let leg = world.get::<RailLeg>(train).unwrap();
            assert_eq!((leg.from, leg.to), (ids[0], ids[2]));
            assert_eq!(leg.path.length, 440.);
            assert_eq!(world.get::<Onboard>(train).unwrap().passengers.len(), 6);
        }
        80 => {
            let position = rail(world, 0, 1);
            press(world, position);
        }
        81 => at(world, 3),
        82 => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::Escape);
        }
        84 => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::Escape);
            assert!(world.resource::<PointerState>().draft.is_none());
            assert_eq!(
                *world.resource::<State<GameState>>().get(),
                GameState::Playing
            );
            assert_eq!(world.resource::<Network>().lines[0].stops.len(), 3);
        }
        90 => {
            at(world, 2);
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .press(MouseButton::Left);
        }
        91 => at(world, 0),
        111 => at(world, 3),
        120 => {
            assert!(world.resource::<Network>().lines[0].closed);
            assert_eq!(
                world.resource::<Network>().lines[0].stops,
                world.resource::<Scenario>().ids
            );
        }
        130 => {
            let position = rail(world, 0, 1);
            press(world, position);
        }
        131 => point(world, None),
        133 => {
            assert!(world.resource::<PointerState>().draft.is_none());
            point(world, Some(Vec2::new(0., 70.)));
        }
        800 => {
            assert_eq!(world.resource::<PassengerStats>().delivered, 9);
            let mut cameras =
                world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
            let (camera, global) = cameras.single(world).unwrap();
            let pixel = camera
                .world_to_viewport(global, Vec3::new(0., 70., 1.))
                .unwrap();
            let mut windows = world.query::<&Window>();
            let pixel = pixel * windows.single(world).unwrap().scale_factor();
            world.spawn(Screenshot::primary_window()).observe(
                move |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
                    let colour = event
                        .image
                        .get_color_at(pixel.x as u32, pixel.y as u32)
                        .unwrap()
                        .to_srgba();
                    assert!(
                        colour.red > 0.9 && colour.green > 0.9 && colour.blue > 0.9,
                        "Old occupied rail must disappear after arrival"
                    );
                    event
                        .image
                        .clone()
                        .try_into_dynamic()
                        .unwrap()
                        .save(artifacts::path("/tmp/mini-metro-insert.png"))
                        .unwrap();
                    scenario.captures += 1;
                },
            );
        }
        850 => {
            assert_eq!(world.resource::<Scenario>().captures, 2);
            println!(
                "Verified rail insertion, two-tunnel validation, loaded-leg preservation, Esc/cursor cancellation, closing-edge insertion, all nine deliveries and old-rail cleanup"
            );
            world.write_message(AppExit::Success);
        }
        _ => {}
    }
}

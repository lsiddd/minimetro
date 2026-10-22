//! Native island land/water pixels, shores, tunnel reservations and passenger delivery.
#[path = "support/artifacts.rs"]
mod artifacts;
use bevy::{
    app::AppExit,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
    time::TimeUpdateStrategy,
};
use mini_metro::{
    application::settings::AudioSettings,
    game::{
        maps::{CityMap, MapSelection},
        network::Network,
        passengers::{Onboard, Passenger, PassengerDemand, PassengerStats, StationQueue},
        state::{GameState, SessionStatus},
        stations::{Shape, Station},
        terrain::{Terrain, TunnelBudget, TunnelUsage},
    },
    presentation::scene::MapCamera,
};
#[derive(Resource, Default)]
struct Scenario {
    frame: usize,
    captured: bool,
}
fn main() {
    mini_metro::build_app()
        .insert_state(GameState::Playing)
        .insert_resource(SessionStatus { started: true })
        .insert_resource(AudioSettings {
            enabled: false,
            ..default()
        })
        .insert_resource(TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_secs_f64(0.05),
        ))
        .init_resource::<Scenario>()
        .add_systems(
            Update,
            drive.after(mini_metro::application::session::SessionActionsSet),
        )
        .run();
}
fn paris_point(x: f32, y: f32) -> Vec2 {
    Vec2::new(x - 600., 337.5 - y) * (800. / 675.)
}
fn capture(world: &mut World) {
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
    let (camera, global) = cameras.single(world).unwrap();
    let probes = [
        (paris_point(620., 390.), false),
        (paris_point(680., 300.), true),
        (paris_point(850., 450.), false),
        (paris_point(810., 330.), true),
    ]
    .map(|(point, water)| {
        (
            camera.world_to_viewport(global, point.extend(0.)).unwrap(),
            water,
        )
    });
    let portal = camera
        .world_to_viewport(
            global,
            (paris_point(670., 347.) + Vec2::new(5., -1.)).extend(2.),
        )
        .unwrap();
    let mut windows = world.query::<&Window>();
    let scale = windows.single(world).unwrap().scale_factor();
    world.spawn(Screenshot::primary_window()).observe(
        move |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
            for (point, water) in probes {
                let point = point * scale;
                let color = event
                    .image
                    .get_color_at(point.x as u32, point.y as u32)
                    .unwrap()
                    .to_srgba();
                if water {
                    assert!(
                        color.blue > color.red + 0.1 && color.green > color.red + 0.08,
                        "Channel missing: {color:?}"
                    );
                } else {
                    assert!(
                        color.red > 0.9 && color.green > 0.9 && color.blue > 0.9,
                        "Island missing: {color:?}"
                    );
                }
            }
            let portal = portal * scale;
            let color = event
                .image
                .get_color_at(portal.x as u32, portal.y as u32)
                .unwrap()
                .to_srgba();
            assert!(
                color.red < 0.45 && color.green < 0.5 && color.blue < 0.5,
                "Island shore portal missing: {color:?}"
            );
            event
                .image
                .clone()
                .try_into_dynamic()
                .unwrap()
                .save(artifacts::path("/tmp/mini-metro-islands.png"))
                .unwrap();
            scenario.captured = true;
        },
    );
}
fn drive(world: &mut World) {
    world.resource_mut::<Scenario>().frame += 1;
    let frame = world.resource::<Scenario>().frame;
    if frame > 20 {
        let waiting: usize = world
            .query::<&StationQueue>()
            .iter(world)
            .map(|queue| queue.passengers.len())
            .sum();
        let riding: usize = world
            .query::<&Onboard>()
            .iter(world)
            .map(|onboard| onboard.passengers.len())
            .sum();
        assert_eq!(
            world.resource::<PassengerStats>().delivered + (waiting + riding) as u64,
            3
        );
    }
    match frame {
        20 => {
            let old = world
                .query_filtered::<Entity, With<Station>>()
                .iter(world)
                .collect::<Vec<_>>();
            for entity in old {
                world.despawn(entity);
            }
            *world.resource_mut::<Terrain>() = CityMap::Paris.terrain();
            world.resource_mut::<MapSelection>().active = CityMap::Paris;
            world.resource_mut::<PassengerDemand>().enabled = false;
            world.resource_mut::<TunnelBudget>().total = 2;
            let ids = [
                (Shape::Circle, paris_point(670., 220.)),
                (Shape::Triangle, paris_point(670., 390.)),
                (Shape::Square, paris_point(670., 510.)),
                (Shape::Diamond, paris_point(850., 450.)),
            ]
            .map(|(shape, position)| {
                assert!(world.resource::<Terrain>().is_land(position, 22.));
                world
                    .spawn((Station { shape, position }, CityMap::Paris.rules().queue()))
                    .id()
            });
            world.resource_mut::<Network>().lines[0].stops = ids[..3].to_vec();
            world
                .get_mut::<StationQueue>(ids[0])
                .unwrap()
                .passengers
                .extend([Passenger::new(Shape::Square); 3]);
            world.resource_mut::<PassengerStats>().generated = 3;
        }
        60 => {
            assert_eq!(world.resource::<TunnelUsage>().used, 2);
            assert_eq!(world.resource::<TunnelUsage>().available, 0);
            capture(world);
        }
        250 => {
            assert_eq!(world.resource::<PassengerStats>().delivered, 3);
            assert!(world.resource::<Scenario>().captured);
            println!(
                "Verified two Paris islands and water channels, safe stations, two island access tunnels and all three deliveries without loss"
            );
            world.write_message(AppExit::Success);
        }
        _ => {}
    }
}

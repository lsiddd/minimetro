//! Native island land/water pixels, shores, tunnel reservations and passenger delivery.
#[path = "support/artifacts.rs"]
mod artifacts;
#[macro_use]
#[path = "support/scenario.rs"]
mod scenario;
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
    captured: bool,
}
fn main() {
    mini_metro::build_app()
        .add_plugins(scenario::SupportPlugin)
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
            drive
                .after(mini_metro::application::session::SessionActionsSet)
                .run_if(scenario::ready),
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
        .world_to_viewport(global, paris_point(670., 347.).extend(2.))
        .unwrap();
    let mut windows = world.query::<&Window>();
    let scale = windows.single(world).unwrap().scale_factor();
    world.spawn(Screenshot::primary_window()).observe(
        move |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
            event
                .image
                .clone()
                .try_into_dynamic()
                .unwrap()
                .save(artifacts::path("mini-metro-islands.png"))
                .unwrap();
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
            // The narrow portal bar is antialiased; measure its interior region
            // rather than one edge pixel. Water and the yellow track fail this ink test.
            let mut ink = 0;
            for y in (portal.y as u32).saturating_sub(4)
                ..=(portal.y as u32 + 4).min(event.image.height() - 1)
            {
                for x in (portal.x as u32).saturating_sub(9)
                    ..=(portal.x as u32 + 9).min(event.image.width() - 1)
                {
                    let color = event.image.get_color_at(x, y).unwrap().to_srgba();
                    if color.red < 0.45 && color.green < 0.5 && color.blue < 0.5 {
                        ink += 1;
                    }
                }
            }
            assert!(
                ink >= 5,
                "Island shore portal missing near {portal:?}: {ink} ink pixels"
            );
            scenario.captured = true;
        },
    );
}
fn drive(world: &mut World) {
    world.resource_scope(|world, mut flow: Mut<scenario::Flow>| advance_scenario(world, &mut flow));
}

fn advance_scenario(world: &mut World, flow: &mut scenario::Flow) {
    scenario::focus(world);
    let stage = flow.step(&["configure city", "verify state", "verify deliveries"]);

    if stage != "configure city" {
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
    match stage {
        "configure city" => {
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
        "verify state" => {
            await_condition!(
                flow,
                world
                    .query_filtered::<&Transform, With<Station>>()
                    .iter(world)
                    .all(|t| t.scale.x >= 0.999)
            );
            await_equal!(flow, world.resource::<TunnelUsage>().used, 2);
            await_equal!(flow, world.resource::<TunnelUsage>().available, 0);
            capture(world);
        }
        "verify deliveries" => {
            await_equal!(flow, world.resource::<PassengerStats>().delivered, 3);
            await_condition!(flow, world.resource::<Scenario>().captured);
            println!(
                "Verified two Paris islands and water channels, safe stations, two island access tunnels and all three deliveries without loss"
            );
            world.write_message(AppExit::Success);
        }
        _ => return,
    }
    flow.advance();
}

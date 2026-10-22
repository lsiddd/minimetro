//! Express/local/partial lane sharing with different station IDs, running trains and edits.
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
    application::{session::SessionAction, settings::AudioSettings},
    game::{
        fleet::Fleet,
        network::{LINE_COLORS, Network},
        passengers::{Onboard, Passenger, PassengerDemand, PassengerStats, StationQueue},
        simulation::{RailLeg, Train, TrainArrived},
        state::{GameState, SessionStatus},
        stations::{CityGenerator, Shape, Station},
        terrain::{River, Terrain, TunnelUsage},
        tracks::path_for,
    },
    presentation::{
        input::PointerState,
        interaction::UiButton,
        scene::MapCamera,
        vehicle_input::{VehicleDragState, VehicleTarget},
    },
};
use std::time::Duration;
#[derive(Resource, Default)]
struct Scenario {
    ids: Vec<Entity>,
    captures: usize,
    old_local: Option<Vec<Vec2>>,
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
        .insert_resource(CityGenerator::seeded(42))
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            0.05,
        )))
        .init_resource::<Scenario>()
        .add_systems(PreUpdate, drive.after(InputSystems).run_if(scenario::ready))
        .add_systems(PostUpdate, verify_arrivals)
        .run();
}
fn verify_arrivals(
    mut arrivals: MessageReader<TrainArrived>,
    scenario: Res<Scenario>,
    trains: Query<&Train>,
) {
    for arrival in arrivals.read() {
        if scenario.ids.len() == 5 && trains.get(arrival.train).is_ok_and(|train| train.line == 0) {
            assert_ne!(
                arrival.station, scenario.ids[1],
                "The express must not stop at the local station"
            );
        }
    }
}
fn point(world: &mut World, position: Vec2) {
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
    let (camera, global) = cameras.single(world).unwrap();
    let cursor = camera
        .world_to_viewport(global, position.extend(0.))
        .unwrap();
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
fn press_button(world: &mut World, action: SessionAction) {
    let position = world
        .query::<(&UiButton, &GlobalTransform)>()
        .iter(world)
        .find(|(button, _)| button.action == action)
        .expect("The stock button must be present")
        .1
        .translation()
        .truncate();
    press(world, position);
}
fn path(
    world: &World,
    line: usize,
    from: usize,
    to: usize,
) -> mini_metro::game::geometry::TrackPath {
    let ids = world.resource::<Scenario>().ids.clone();
    path_for(
        world.resource::<Network>(),
        line,
        ids[from],
        ids[to],
        |entity| world.get::<Station>(entity).map(|station| station.position),
    )
    .unwrap()
}
fn capture(world: &mut World, output: &'static str, probes: Vec<(Vec2, Option<Color>)>) {
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
    let (camera, global) = cameras.single(world).unwrap();
    let probes = probes
        .into_iter()
        .map(|(point, color)| {
            (
                camera.world_to_viewport(global, point.extend(1.)).unwrap(),
                color,
            )
        })
        .collect::<Vec<_>>();
    let mut windows = world.query::<&Window>();
    let scale = windows.single(world).unwrap().scale_factor();
    world.spawn(Screenshot::primary_window()).observe(
        move |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
            for (point, color) in &probes {
                let point = *point * scale;
                let actual = event
                    .image
                    .get_color_at(point.x as u32, point.y as u32)
                    .unwrap()
                    .to_srgba();
                if let Some(color) = color {
                    let expected = color.to_srgba();
                    assert!(
                        (actual.red - expected.red).abs()
                            + (actual.green - expected.green).abs()
                            + (actual.blue - expected.blue).abs()
                            < 0.25,
                        "Hidden partial lane: {actual:?}"
                    );
                } else {
                    assert!(
                        actual.red > 0.9 && actual.green > 0.9 && actual.blue > 0.9,
                        "Obsolete partial lane remains visible: {actual:?}"
                    );
                }
            }
            event
                .image
                .clone()
                .try_into_dynamic()
                .unwrap()
                .save(artifacts::path(output))
                .unwrap();
            scenario.captures += 1;
        },
    );
}
fn verify(world: &mut World) {
    let mut trains = world.query::<(&Train, &RailLeg, &Transform)>();
    for (train, leg, transform) in trains.iter(world) {
        assert!(
            leg.path
                .sample(train.distance)
                .0
                .distance(transform.translation.truncate())
                < 0.01
        );
    }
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
    world.resource_scope(|world, mut flow: Mut<scenario::Flow>| advance_scenario(world, &mut flow));
}

fn advance_scenario(world: &mut World, flow: &mut scenario::Flow) {
    scenario::focus(world);
    let stage = flow.step(&[
        "configure city",
        "verify state",
        "capture partial",
        "apply fixture change",
        "verify state (2)",
        "apply DeployTrain",
        "apply fixture change (2)",
        "verify state (3)",
        "release Left",
        "begin drag",
        "press Escape",
        "release Escape",
        "release Left (2)",
        "press Digit2",
        "release Digit2",
        "press Right",
        "release Right",
        "verify state (4)",
        "press Digit3",
        "release Digit3",
        "press Backspace",
        "release Backspace",
        "capture partial edited",
        "verify state (5)",
    ]);

    if stage != "configure city" {
        verify(world);
    }

    match stage {
        "configure city" => {
            world.resource_mut::<PassengerDemand>().enabled = false;
            let mut old = world.query_filtered::<Entity, Or<(With<Station>, With<Train>)>>();
            let old = old.iter(world).collect::<Vec<_>>();
            for entity in old {
                world.despawn(entity);
            }
            *world.resource_mut::<Network>() = default();
            *world.resource_mut::<Terrain>() = Terrain {
                river: Some(River {
                    centers: vec![Vec2::new(-1000., -500.), Vec2::new(1000., 500.)],
                    half_width: 15.,
                    ..default()
                }),
            };
            let ids = [
                (Shape::Circle, Vec2::new(-320., -100.)),
                (Shape::Triangle, Vec2::new(-40., -100.)),
                (Shape::Square, Vec2::new(260., -100.)),
                (Shape::Star, Vec2::new(-100., -100.)),
                (Shape::Diamond, Vec2::new(140., -100.)),
            ]
            .map(|(shape, position)| world.spawn(Station { shape, position }).id());
            world.resource_mut::<Scenario>().ids = ids.to_vec();
            {
                let mut network = world.resource_mut::<Network>();
                network.lines[0].stops = vec![ids[0], ids[2]];
                network.lines[1].stops = ids[..3].to_vec();
                network.lines[2].stops = vec![ids[4], ids[3]];
            }
            let mut queue = world.get_mut::<StationQueue>(ids[0]).unwrap();
            queue.passengers.extend([Passenger::new(Shape::Square); 4]);
            queue
                .passengers
                .extend([Passenger::new(Shape::Triangle); 4]);
            world.resource_mut::<PassengerStats>().generated = 8;
        }
        "verify state" => await_equal!(flow, world.resource::<TunnelUsage>().used, 2),
        "capture partial" => {
            let probes = [(0, 0, 2), (1, 1, 2), (2, 3, 4)]
                .into_iter()
                .map(|(line, from, to)| {
                    let lane = path(world, line, from, to);
                    let point = Vec2::new(40., -100.);
                    (
                        lane.sample(lane.project(point).0).0,
                        Some(LINE_COLORS[line]),
                    )
                })
                .collect();
            capture(world, "/tmp/mini-metro-partial.png", probes);
        }
        "apply fixture change" => {
            world.resource_mut::<Fleet>().locomotives = 4;
        }
        "verify state (2)" => {
            let ids = world.resource::<Scenario>().ids.clone();
            let mut trains = world.query::<(&Train, &RailLeg, &Transform)>();
            let (train, leg, transform) = trains
                .iter(world)
                .find(|(train, _, _)| train.line == 0)
                .unwrap();
            await_equal!(flow, (leg.from, leg.to), (ids[0], ids[2]));
            await_equal!(flow, train.dwell, 0.);
            await_condition!(flow, transform.translation.x > -40.);
        }
        "apply DeployTrain" => press_button(world, SessionAction::DeployTrain),
        "apply fixture change (2)" => {
            let lane = path(world, 2, 4, 3);
            let distance = lane.project(Vec2::new(40., -86.)).0;
            point(world, lane.sample(distance).0);
        }
        "verify state (3)" => {
            await_condition!(
                flow,
                matches!(world.resource::<VehicleDragState>().drag.unwrap().target, Some(VehicleTarget::Rail(target)) if target.line == 2)
            );
        }
        "release Left" | "release Left (2)" => {
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .release(MouseButton::Left);
        }
        "begin drag" => press(world, Vec2::new(60., -86.)),
        "press Escape" => {
            await_equal!(
                flow,
                world
                    .resource::<PointerState>()
                    .draft
                    .as_ref()
                    .unwrap()
                    .line,
                2
            );
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::Escape);
        }
        "release Escape" => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::Escape);
        }
        "press Digit2" => {
            let mut trains = world.query::<(&Train, &RailLeg)>();
            let old = trains
                .iter(world)
                .find(|(train, _)| train.line == 1)
                .unwrap()
                .1
                .path
                .points
                .clone();
            world.resource_mut::<Scenario>().old_local = Some(old);
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::Digit2);
        }
        "release Digit2" => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::Digit2);
        }
        "press Right" => {
            point(world, Vec2::new(-40., -100.));
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .press(MouseButton::Right);
        }
        "release Right" => {
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .release(MouseButton::Right);
        }
        "verify state (4)" => {
            let ids = world.resource::<Scenario>().ids.clone();
            await_equal!(
                flow,
                world.resource::<Network>().lines[1].stops,
                vec![ids[0], ids[2]]
            );
            let mut trains = world.query::<(&Train, &RailLeg)>();
            let (_, old) = trains
                .iter(world)
                .find(|(train, _)| train.line == 1)
                .unwrap();
            await_equal!(flow, old.from, ids[1]);
            await_equal!(
                flow,
                old.path.points,
                *world.resource::<Scenario>().old_local.as_ref().unwrap()
            );
        }
        "press Digit3" => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::Digit3);
        }
        "release Digit3" => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::Digit3);
        }
        "press Backspace" => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(KeyCode::Backspace);
        }
        "release Backspace" => {
            world
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(KeyCode::Backspace);
        }
        "capture partial edited" => {
            await_equal!(flow, world.resource::<PassengerStats>().delivered, 8);
            await_condition!(flow, world.resource::<Network>().lines[2].stops.is_empty());
            let mut trains = world.query::<&Train>();
            await_equal!(flow, trains.iter(world).count(), 2);
            await_equal!(flow, world.resource::<TunnelUsage>().used, 2);
            capture(
                world,
                "/tmp/mini-metro-partial-edited.png",
                vec![(Vec2::new(40., -86.), None)],
            );
        }
        "verify state (5)" => {
            await_equal!(flow, world.resource::<Scenario>().captures, 2);
            println!(
                "Verified partial/express/local lane pixels, physical train paths, express bypass, stock and route picking, stable occupied paths, eight deliveries and obsolete lane cleanup"
            );
            world.write_message(AppExit::Success);
        }
        _ => return,
    }
    flow.advance();
}

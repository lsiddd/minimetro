//! Native regression for live growth beyond the former 24-station limit.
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
    application::{session::SessionAction, settings::AudioSettings},
    game::{
        modes::{GameMode, ModeSelection},
        passengers::{PassengerDemand, StationQueue},
        state::{DAY_SECONDS, GameClock, GameState, SessionStatus},
        stations::{CityGenerator, MIN_SPACING, STATION_RADIUS, Shape, Station},
        terrain::Terrain,
    },
    presentation::scene::MapCamera,
};
#[derive(Resource, Default)]
struct Scenario {
    initial: Vec<Entity>,
    frozen: (usize, f64),
    captures: usize,
    previous: Vec<(Entity, Shape, Vec2)>,
    replacement: Option<(Entity, Shape)>,
}
fn replacement_mode() -> bool {
    std::env::args().any(|arg| arg == "--replacement")
}
fn main() {
    mini_metro::build_app()
        .add_plugins(scenario::SupportPlugin)
        .insert_state(GameState::Playing)
        .insert_resource(SessionStatus { started: true })
        .insert_resource(ModeSelection {
            selected: GameMode::Endless,
            active: GameMode::Endless,
        })
        .insert_resource(AudioSettings {
            enabled: false,
            ..default()
        })
        .insert_resource(CityGenerator::seeded(42))
        .insert_resource(TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_millis(250),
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
fn positions(world: &mut World) -> Vec<Vec2> {
    world
        .query::<&Station>()
        .iter(world)
        .map(|station| station.position)
        .collect()
}
fn verify(world: &mut World) {
    let points = positions(world);
    for (index, point) in points.iter().enumerate() {
        assert!(point.x.abs() <= 684. && point.y.abs() <= 396.);
        assert!(
            world
                .resource::<Terrain>()
                .is_land(*point, STATION_RADIUS + 8.)
        );
        assert!(
            points
                .iter()
                .skip(index + 1)
                .all(|other| point.distance(*other) >= MIN_SPACING)
        );
    }
    assert!(
        world
            .query::<&StationQueue>()
            .iter(world)
            .all(|queue| queue.capacity == 6 && queue.passengers.is_empty())
    );
}
fn capture(world: &mut World) {
    let initial = world.resource::<Scenario>().initial.clone();
    let replacement = world.resource::<Scenario>().replacement;
    let point = world
        .query::<(Entity, &Station)>()
        .iter(world)
        .find(|(entity, _)| {
            replacement.map_or(!initial.contains(entity), |(target, _)| target == *entity)
        })
        .unwrap()
        .1
        .position;
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>();
    let (camera, global) = cameras.single(world).unwrap();
    let center = camera.world_to_viewport(global, point.extend(0.)).unwrap();
    let mut windows = world.query::<&Window>();
    let center = center * windows.single(world).unwrap().scale_factor();
    world.spawn(Screenshot::primary_window()).observe(
        move |event: On<ScreenshotCaptured>, mut scenario: ResMut<Scenario>| {
            let image = &event.image;
            let mut ink = 0;
            for y in center.y as u32 - 14..=center.y as u32 + 14 {
                for x in center.x as u32 - 14..=center.x as u32 + 14 {
                    let color = image.get_color_at(x, y).unwrap().to_srgba();
                    if color.red < 0.4 && color.green < 0.4 && color.blue < 0.4 {
                        ink += 1;
                    }
                }
            }
            assert!(
                ink > 10,
                "New station did not render after crossing 24 stations"
            );
            image
                .clone()
                .try_into_dynamic()
                .unwrap()
                .save(artifacts::path(if replacement.is_some() {
                    "/tmp/mini-metro-station-replacement.png"
                } else {
                    "/tmp/mini-metro-growth.png"
                }))
                .unwrap();
            scenario.captures += 1;
        },
    );
}
fn drive(world: &mut World) {
    world.resource_scope(|world, mut flow: Mut<scenario::Flow>| advance_scenario(world, &mut flow));
}

fn advance_scenario(world: &mut World, flow: &mut scenario::Flow) {
    scenario::focus(world);
    let stages: &[&str] = if replacement_mode() {
        &[
            "configure seeded city",
            "observe live square replacement",
            "capture replacement glyph",
            "verify replacement capture",
        ]
    } else {
        &[
            "configure seeded city",
            "observe growth past 24 stations",
            "capture new station",
            "pause growth",
            "record paused city",
            "observe frozen growth",
            "resume growth",
            "verify resumed growth",
        ]
    };
    let stage = flow.step(stages);
    if stage != "configure seeded city" && replacement_mode() {
        let previous = world.resource::<Scenario>().previous.clone();
        let current = world
            .query::<(Entity, &Station)>()
            .iter(world)
            .map(|(id, station)| (id, station.shape, station.position))
            .collect::<Vec<_>>();
        for (entity, old, position) in previous {
            let (_, shape, point) = current.iter().find(|(id, _, _)| *id == entity).unwrap();
            assert_eq!(*point, position, "Growth moved an existing station");
            if *shape != old {
                assert!(!old.is_special());
                assert!(matches!(shape, Shape::Star | Shape::Cross | Shape::Wedge));
                if old == Shape::Square && world.resource::<Scenario>().replacement.is_none() {
                    world.resource_mut::<Scenario>().replacement = Some((entity, *shape));
                }
            }
        }
        world.resource_mut::<Scenario>().previous = current;
    }
    match stage {
        "configure seeded city" => {
            let old = world
                .query_filtered::<Entity, With<Station>>()
                .iter(world)
                .collect::<Vec<_>>();
            for entity in old {
                world.despawn(entity);
            }
            world.resource_mut::<PassengerDemand>().enabled = false;
            world.resource_mut::<GameClock>().elapsed = 56. * DAY_SECONDS;
            // Exercise an actual replacement; arbitrary schedules need not
            // introduce a replacing special shape inside this fixture's window.
            world.insert_resource(CityGenerator::seeded(if replacement_mode() {
                15
            } else {
                42
            }));
            let terrain = world.resource::<Terrain>().clone();
            let mut generator = CityGenerator::seeded(100);
            let mut occupied = Vec::new();
            let mut ids = Vec::new();
            for index in 0..24 {
                let station = generator
                    .next_station_in(
                        &occupied,
                        if replacement_mode() {
                            Shape::Square
                        } else {
                            Shape::BASIC[index % 3]
                        },
                        &terrain,
                        Vec2::new(684., 396.),
                    )
                    .unwrap();
                occupied.push(station.position);
                ids.push(world.spawn(station).id());
            }
            world.resource_mut::<Scenario>().initial = ids;
            let previous = world
                .query::<(Entity, &Station)>()
                .iter(world)
                .map(|(entity, station)| (entity, station.shape, station.position))
                .collect();
            world.resource_mut::<Scenario>().previous = previous;
        }
        "observe live square replacement" => {
            await_condition!(flow, world.resource::<Scenario>().replacement.is_some());
        }
        "observe growth past 24 stations" => {
            await_condition!(flow, positions(world).len() > 24);
        }
        "capture replacement glyph" | "capture new station" => {
            verify(world);
            capture(world);
        }
        "verify replacement capture" => {
            await_equal!(flow, world.resource::<Scenario>().captures, 1);
            let (entity, shape) = world.resource::<Scenario>().replacement.unwrap();
            assert_eq!(world.get::<Station>(entity).unwrap().shape, shape);
            println!(
                "Verified live Square replacement, preserved entity/position/queues and rendered special glyph"
            );
            world.write_message(AppExit::Success);
        }
        "pause growth" => {
            world.write_message(SessionAction::Pause);
        }
        "record paused city" => {
            await_equal!(
                flow,
                *world.resource::<State<GameState>>().get(),
                GameState::Paused
            );
            world.resource_mut::<Scenario>().frozen = (
                positions(world).len(),
                world.resource::<GameClock>().elapsed,
            );
        }
        "observe frozen growth" => {
            assert_eq!(
                (
                    positions(world).len(),
                    world.resource::<GameClock>().elapsed
                ),
                world.resource::<Scenario>().frozen
            );
            if !flow.observe_for(
                world.resource::<Time<Real>>().delta(),
                std::time::Duration::from_secs(1),
            ) {
                return;
            }
        }
        "resume growth" => {
            world.write_message(SessionAction::Resume);
        }
        "verify resumed growth" => {
            await_equal!(
                flow,
                *world.resource::<State<GameState>>().get(),
                GameState::Playing
            );
            await_condition!(
                flow,
                world.resource::<GameClock>().elapsed > world.resource::<Scenario>().frozen.1
            );
            await_equal!(flow, world.resource::<Scenario>().captures, 1);
            verify(world);
            println!(
                "Verified growth past 24 stations, rendered glyphs, land clearance, spacing, pause and resume"
            );
            world.write_message(AppExit::Success);
        }
        _ => return,
    }
    flow.advance();
}

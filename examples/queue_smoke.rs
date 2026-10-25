//! Render a 4096-rider queue, verify destination counters on the GPU, then exit.
#[path = "support/artifacts.rs"]
mod artifacts;
#[macro_use]
#[path = "support/scenario.rs"]
mod scenario;
use bevy::{
    app::AppExit,
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured},
};
use mini_metro::{
    application::{agent::observe_world, session::SessionAction, settings::Appearance},
    game::{
        passengers::{Passenger, PassengerDemand, StationQueue},
        state::GameState,
        stations::{Shape, Station},
    },
    presentation::scene::MapCamera,
};

#[derive(Resource, Default)]
struct QueueStation(Option<Entity>);
#[derive(Resource, Default)]
struct Captured(bool);

fn main() {
    let mut demand = PassengerDemand::seeded(42);
    demand.enabled = false;
    mini_metro::build_app()
        .add_plugins(scenario::SupportPlugin)
        .insert_state(GameState::Paused)
        .insert_resource(demand)
        .init_resource::<QueueStation>()
        .init_resource::<Captured>()
        .add_systems(Update, run.run_if(scenario::ready))
        .run();
}

fn run(world: &mut World) {
    let stage = world.resource_mut::<scenario::Flow>().step(&[
        "fill queue",
        "capture day counters",
        "toggle night",
        "capture night counters",
        "await capture",
    ]);
    if stage == "fill queue" {
        let Some(station) = world
            .query_filtered::<Entity, With<Station>>()
            .iter(world)
            .next()
        else {
            return;
        };
        let others = world
            .query_filtered::<Entity, With<Station>>()
            .iter(world)
            .filter(|entity| *entity != station)
            .collect::<Vec<_>>();
        for (index, other) in others.into_iter().enumerate() {
            let position = Vec2::new(200. + index as f32 * 160., -180.);
            world.get_mut::<Station>(other).unwrap().position = position;
            world.get_mut::<Transform>(other).unwrap().translation = position.extend(5.);
        }
        world.get_mut::<Station>(station).unwrap().position = Vec2::new(-200., 100.);
        world.get_mut::<Transform>(station).unwrap().translation = Vec3::new(-200., 100., 5.);
        world.get_mut::<StationQueue>(station).unwrap().passengers = (0..4096)
            .map(|index| Passenger::new(Shape::ALL[index % Shape::ALL.len()]))
            .collect();
        world.resource_mut::<QueueStation>().0 = Some(station);
        world.resource_mut::<scenario::Flow>().advance();
    } else if stage == "toggle night" {
        if !world.resource::<Captured>().0 {
            return;
        }
        world.write_message(SessionAction::ToggleNight);
        world.resource_mut::<scenario::Flow>().advance();
    } else if stage.starts_with("capture ") {
        let station = world.resource::<QueueStation>().0.unwrap();
        if !scenario::stations_revealed(world) || !scenario::queue_revealed(world, station) {
            return;
        }
        let ready = world
            .query::<(&ChildOf, &Text2d, &bevy::text::TextLayoutInfo)>()
            .iter(world)
            .filter(|(parent, _, _)| parent.parent() == station)
            .filter(|(_, text, layout)| {
                layout.glyphs.len() == text.0.len() && layout.size.min_element() > 0.
            })
            .count();
        if ready != Shape::ALL.len() {
            return;
        }
        let labels = world
            .query::<(&ChildOf, &Text2d, &GlobalTransform)>()
            .iter(world)
            .filter(|(parent, _, _)| parent.parent() == station)
            .map(|(_, text, pose)| (text.0.parse::<usize>().unwrap(), pose.translation()))
            .collect::<Vec<_>>();
        if labels.len() != Shape::ALL.len() {
            return;
        }
        assert_eq!(
            labels.iter().map(|(count, _)| count).sum::<usize>(),
            4096 - 24
        );
        let observation = observe_world(world, 0);
        assert!(
            observation
                .stations
                .iter()
                .any(|station| station.queue.len() == 4096)
        );
        let (camera, pose) = world
            .query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>()
            .single(world)
            .unwrap();
        let points = labels
            .into_iter()
            .map(|(_, position)| camera.world_to_viewport(pose, position).unwrap())
            .collect::<Vec<_>>();
        let night = world.resource::<Appearance>().night;
        let path = artifacts::path(if night {
            "mini-metro-compact-queue-night.png"
        } else {
            "mini-metro-compact-queue.png"
        });
        world.commands().spawn(Screenshot::primary_window())
            .observe(move |capture: On<ScreenshotCaptured>, mut exit: MessageWriter<AppExit>, mut captured: ResMut<Captured>| {
                capture.image.clone().try_into_dynamic().expect("Readable captured image").save(&path).expect("Save queue diagnostics before pixel verification");
                for point in &points {
                    let mut ink = 0;
                    for y in (point.y as u32).saturating_sub(8)..(point.y as u32 + 8).min(capture.image.height()) {
                        for x in point.x as u32..(point.x as u32 + 30).min(capture.image.width()) {
                            let red = capture.image.get_color_at(x, y).unwrap().to_srgba().red;
                            if (night && red > 0.5) || (!night && red < 0.5) { ink += 1; }
                        }
                    }
                    assert!(ink > 5, "Missing rendered queue count at {point}");
                }
                println!("Verified 4096 riders as 24 FIFO glyphs and 10 destination counts (night={night})");
                if night { exit.write(AppExit::Success); } else { captured.0 = true; }
            });
        world.resource_mut::<scenario::Flow>().advance();
    }
}

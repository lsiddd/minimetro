//! Export real clean PNGs from playing and paused sessions without advancing them.
use bevy::{
    app::AppExit,
    asset::RenderAssetUsages,
    image::{CompressedImageFormats, ImageSampler, ImageType},
    prelude::*,
};
use mini_metro::{
    application::session::SessionAction,
    game::state::{GameClock, GameState},
    presentation::{interaction::UiButton, photo::Photo},
};
#[derive(Resource, Default)]
struct Scenario {
    frame: usize,
    stage: usize,
    frozen: Option<f32>,
    previous: Option<std::path::PathBuf>,
    frozen_load: Option<(usize, usize)>,
    frozen_scales: Option<Vec<(Entity, Vec3)>>,
}
fn main() {
    assert!(
        std::env::var_os("MINIMETRO_PHOTO_DIR").is_some(),
        "Use an isolated photo directory"
    );
    mini_metro::build_app()
        .insert_state(GameState::Playing)
        .init_resource::<Scenario>()
        .add_systems(
            Update,
            drive.after(mini_metro::application::session::SessionActionsSet),
        )
        .run();
}
fn check(path: &std::path::Path) {
    let bytes = std::fs::read(path).unwrap();
    let image = Image::from_buffer(
        &bytes,
        ImageType::Extension("png"),
        CompressedImageFormats::NONE,
        true,
        ImageSampler::default(),
        RenderAssetUsages::default(),
    )
    .unwrap();
    assert!(image.width() > 600 && image.height() > 400);
    // Former HUD and palette regions must contain only the light map background.
    for y in [30, 60, image.height() - 50] {
        for x in (30..image.width() - 30).step_by(10) {
            let color = image.get_color_at(x, y).unwrap().to_srgba();
            assert!(
                color.red > 0.9 && color.green > 0.9 && color.blue > 0.9,
                "UI leaked into photo at {x},{y}: {color:?}"
            );
        }
    }
}
fn drive(world: &mut World) {
    world.resource_mut::<Scenario>().frame += 1;
    let frame = world.resource::<Scenario>().frame;
    assert!(frame < 600, "Photo scenario timed out");
    let state = *world.resource::<State<GameState>>().get();
    if frame == 15 {
        world
            .resource_mut::<mini_metro::game::passengers::PassengerDemand>()
            .enabled = false;
        let stations = world
            .query::<(Entity, &mini_metro::game::stations::Station)>()
            .iter(world)
            .map(|(entity, station)| (entity, station.shape))
            .collect::<Vec<_>>();
        world
            .resource_mut::<mini_metro::game::network::Network>()
            .lines[0]
            .stops = stations.iter().map(|(entity, _)| *entity).collect();
        world
            .get_mut::<mini_metro::game::passengers::StationQueue>(stations[0].0)
            .unwrap()
            .passengers
            .extend([mini_metro::game::passengers::Passenger::new(stations[2].1); 12]);
        world
            .resource_mut::<mini_metro::game::passengers::PassengerStats>()
            .generated = 12;
    }
    if frame == 24 {
        world.spawn(mini_metro::game::stations::Station {
            shape: mini_metro::game::stations::Shape::Star,
            position: Vec2::new(-280., 150.),
        });
    }
    if frame == 25 {
        world.write_message(SessionAction::TakePhoto);
    }
    if state == GameState::Photo {
        let mut scales = world
            .query::<(Entity, &mini_metro::game::stations::Station, &Transform)>()
            .iter(world)
            .map(|(entity, _, transform)| (entity, transform.scale))
            .collect::<Vec<_>>();
        scales.sort_by_key(|(entity, _)| *entity);
        if let Some(previous) = &world.resource::<Scenario>().frozen_scales {
            assert_eq!(
                &scales, previous,
                "Station appearance advanced during a photo"
            );
        } else {
            world.resource_mut::<Scenario>().frozen_scales = Some(scales);
        }
        let elapsed = world.resource::<GameClock>().elapsed;
        let load = (
            world
                .query::<&mini_metro::game::passengers::StationQueue>()
                .iter(world)
                .map(|queue| queue.passengers.len())
                .sum(),
            world
                .query::<&mini_metro::game::passengers::Onboard>()
                .iter(world)
                .map(|onboard| onboard.passengers.len())
                .sum(),
        );
        if let Some(previous) = world.resource::<Scenario>().frozen_load {
            assert_eq!(load, previous);
        } else {
            world.resource_mut::<Scenario>().frozen_load = Some(load);
        }
        let previous = world.resource::<Scenario>().frozen;
        if let Some(previous) = previous {
            assert_eq!(elapsed, previous);
        } else {
            world.resource_mut::<Scenario>().frozen = Some(elapsed);
        }
        if previous.is_some() {
            assert_eq!(world.query::<&UiButton>().iter(world).count(), 0);
        }
        return;
    }
    if frame >= 45 && std::env::args().any(|argument| argument == "--expect-failure") {
        assert_eq!(state, GameState::Playing);
        assert!(world.resource::<Photo>().last_path.is_none());
        assert!(
            world
                .resource::<Photo>()
                .notice
                .as_ref()
                .is_some_and(|notice| notice.starts_with("Falha ao salvar foto:"))
        );
        assert!(world.query::<&UiButton>().iter(world).count() > 0);
        println!("Verified an actual filesystem error restores the live session and its controls");
        world.write_message(AppExit::Success);
        return;
    }
    if let Some(path) = world.resource::<Photo>().last_path.clone() {
        let stage = world.resource::<Scenario>().stage;
        if stage == 0 {
            assert_eq!(state, GameState::Playing);
            check(&path);
            let mut scenario = world.resource_mut::<Scenario>();
            scenario.previous = Some(path);
            scenario.stage = 1;
            scenario.frozen = None;
            scenario.frozen_load = None;
            scenario.frozen_scales = None;
            world.write_message(SessionAction::Pause);
        } else if stage == 1 && state == GameState::Paused {
            world.resource_mut::<Scenario>().stage = 2;
            world.write_message(SessionAction::TakePhoto);
        } else if stage == 2 && world.resource::<Scenario>().previous.as_ref() != Some(&path) {
            assert_eq!(state, GameState::Paused);
            check(&path);
            world.resource_mut::<Scenario>().stage = 3;
        } else if stage == 3 {
            assert!(world.query::<&UiButton>().iter(world).count() > 0);
            println!(
                "Verified two clean exported PNGs, hidden controls/palette, frozen clock and restoration of playing/paused state"
            );
            world.write_message(AppExit::Success);
        }
    }
}

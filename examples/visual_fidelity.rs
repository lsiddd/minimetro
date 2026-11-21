//! Fixed-seed, fixed-viewport captures of the London fidelity surfaces.
use crate::artifacts;
use bevy::{
    app::{AppExit, PluginGroup},
    camera::RenderTarget,
    prelude::*,
    render::{
        render_resource::TextureFormat,
        view::screenshot::{Screenshot, ScreenshotCaptured},
    },
    time::TimeUpdateStrategy,
};
use mini_metro::{
    application::{
        session::{MenuFlow, MenuScreen, SessionAction},
        settings::{Appearance, Language, UserPreferences},
    },
    game::{
        maps::{CityMap, MapSelection},
        modes::{GameMode, ModeSelection},
        network::Network,
        passengers::{Passenger, PassengerDemand, PassengerStats, StationQueue},
        progression::{Upgrade, WeeklyProgress},
        state::{GameClock, GameResult, GameState},
        stations::Station,
    },
};
#[derive(Resource, Default)]
struct Flow {
    retries: usize,
    stage: usize,
    configured: bool,
    pending: bool,
    settle_at: f64,
}
const SHOTS: &[&str] = &[
    "fidelity-home.png",
    "fidelity-city.png",
    "fidelity-modes.png",
    "fidelity-options-pt.png",
    "fidelity-options-en.png",
    "fidelity-london-opening.png",
    "fidelity-pause.png",
    "fidelity-weekly-locomotive.png",
    "fidelity-weekly-choice.png",
    "fidelity-night.png",
    "fidelity-queue.png",
    "fidelity-defeat.png",
    "fidelity-phone.png",
];
#[derive(Resource)]
struct OffscreenSurface(Handle<Image>);

/// No Winit plugin, event loop, native window or sound device is created.
fn offscreen_main() {
    let mut app = App::new();
    app.add_plugins(DefaultPlugins.build().disable::<bevy::winit::WinitPlugin>())
        .add_plugins((
            mini_metro::game::GamePlugin,
            mini_metro::application::ApplicationPlugin,
            mini_metro::presentation::PresentationPlugin,
        ))
        .insert_resource(TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_nanos(16_666_667),
        ))
        .init_resource::<Flow>()
        .add_systems(PostStartup, offscreen_target)
        .add_systems(PreUpdate, isolate_input.after(bevy::input::InputSystems))
        .add_systems(Update, drive);
    assert!(
        !app.is_plugin_added::<bevy::winit::WinitPlugin>(),
        "Offscreen validation must never create a native window"
    );
    let seed = std::env::var("MINIMETRO_SEED")
        .expect("Offscreen captures require an explicit seed")
        .parse::<u64>()
        .unwrap();
    metro_sim::configure_seed(&mut app, seed);
    use mini_metro::{
        application::session::SessionActionsSet,
        game::schedule::GameSet,
        presentation::{input, vehicle_input},
    };
    app.configure_sets(
        Update,
        (
            GameSet::FleetCommands
                .after(vehicle_input::VehicleInputSet)
                .before(input::MapInputSet),
            GameSet::EditingCommands.after(input::MapInputSet),
            GameSet::Transfers.after(input::MapInputSet),
            SessionActionsSet.before(input::MapInputSet),
        ),
    );
    app.finish();
    app.cleanup();
    for _ in 0..2400 {
        app.update();
        if let Some(exit) = app.should_exit() {
            assert!(matches!(exit, AppExit::Success));
            return;
        }
    }
    panic!("Offscreen capture did not complete within 2400 fixed updates");
}
fn offscreen_target(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    camera: Single<Entity, With<mini_metro::presentation::scene::MapCamera>>,
) {
    let image = images.add(Image::new_target_texture(
        2340,
        1080,
        TextureFormat::Rgba8UnormSrgb,
        None,
    ));
    commands
        .entity(*camera)
        .insert(RenderTarget::Image(image.clone().into()));
    commands.insert_resource(OffscreenSurface(image));
}
pub fn scenario_main() {
    if std::env::var("MINIMETRO_OFFSCREEN").as_deref() == Ok("1") {
        offscreen_main();
        return;
    }
    mini_metro::build_app()
        .insert_resource(TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_nanos(16_666_667),
        ))
        .init_resource::<Flow>()
        .add_systems(PreUpdate, isolate_input.after(bevy::input::InputSystems))
        .add_systems(Update, drive)
        .run();
}
fn isolate_input(
    mut keys: ResMut<ButtonInput<KeyCode>>,
    mut mouse: ResMut<ButtonInput<MouseButton>>,
    mut window: Single<&mut Window>,
) {
    keys.reset_all();
    mouse.reset_all();
    window.bypass_change_detection().focused = true;
}
fn expected_state(stage: usize) -> GameState {
    match stage {
        0..=4 => GameState::Menu,
        5 | 9 | 10 | 12 => GameState::Playing,
        6 => GameState::Paused,
        7 | 8 => GameState::Upgrade,
        11 => GameState::GameOver,
        _ => GameState::Menu,
    }
}
fn configure(world: &mut World, stage: usize) {
    let mut window = world.query::<&mut Window>().single_mut(world).unwrap();
    window.focused = true;
    if stage == 0 {
        window.resolution.set_scale_factor_override(Some(1.));
        window.resolution.set_physical_resolution(2340, 1080);
    }
    if stage == 12 {
        window.resolution.set_physical_resolution(640, 360);
    }
    if stage == 12
        && let Some(target) = world.get_resource::<OffscreenSurface>()
    {
        let image = target.0.clone();
        *world
            .resource_mut::<Assets<Image>>()
            .get_mut(&image)
            .unwrap() = Image::new_target_texture(640, 360, TextureFormat::Rgba8UnormSrgb, None);
    }
    if stage == 0 {
        let font = world.resource::<mini_metro::presentation::ui::FontProvenance>();
        std::fs::write(
            artifacts::path("font-provenance.json"),
            serde_json::to_vec_pretty(font).unwrap(),
        )
        .unwrap();
    }
    match stage {
        0 => {
            world
                .resource_mut::<mini_metro::game::state::SessionStatus>()
                .started = true;
        }
        1 => {
            world.resource_mut::<MenuFlow>().screen = MenuScreen::Cities;
            world.resource_mut::<MapSelection>().selected = CityMap::London;
        }
        2 => world.resource_mut::<MenuFlow>().screen = MenuScreen::Modes,
        3 => world.resource_mut::<MenuFlow>().screen = MenuScreen::Options,
        4 => world.resource_mut::<UserPreferences>().language = Language::English,
        5 => {
            world.resource_mut::<UserPreferences>().language = Language::Portuguese;
            world.resource_mut::<ModeSelection>().selected = GameMode::Normal;
            world.write_message(SessionAction::NewGame);
        }
        6 => {
            world.resource_mut::<PassengerDemand>().enabled = false;
            world.write_message(SessionAction::Pause);
        }
        7 => {
            let mut weekly = world.resource_mut::<WeeklyProgress>();
            weekly.week = 1;
            weekly.offers = Some([Upgrade::Carriage, Upgrade::Tunnels]);
            weekly.locomotive_pending = true;
            world
                .resource_mut::<NextState<GameState>>()
                .set(GameState::Upgrade);
        }
        8 => {
            world.write_message(SessionAction::AcknowledgeLocomotive);
        }
        9 => {
            let mut weekly = world.resource_mut::<WeeklyProgress>();
            weekly.offers = None;
            weekly.locomotive_pending = false;
            world
                .resource_mut::<NextState<GameState>>()
                .set(GameState::Playing);
            world.resource_mut::<Appearance>().night = true;
        }
        10 => {
            world.resource_mut::<Appearance>().night = false;
            let mut ids = world
                .query::<(Entity, &Station)>()
                .iter(world)
                .map(|(e, s)| (e, s.position))
                .collect::<Vec<_>>();
            ids.sort_by_key(|(entity, _)| entity.to_bits());
            let route = ids.iter().map(|(e, _)| *e).collect::<Vec<_>>();
            world.resource_mut::<Network>().lines[0].stops = route.clone();
            let dest = world.get::<Station>(route[1]).unwrap().shape;
            world.get_mut::<StationQueue>(route[0]).unwrap().passengers =
                std::iter::repeat_n(Passenger::new(dest), 24).collect();
            world.resource_mut::<PassengerStats>().generated += 24;
            world.resource_mut::<GameClock>().elapsed = 40.;
        }
        11 => {
            let station = world
                .query::<Entity>()
                .iter(world)
                .find(|e| world.get::<Station>(*e).is_some())
                .unwrap();
            let mut result = world.resource_mut::<GameResult>();
            result.station = Some(station);
            result.delivered = 100;
            result.days = 3;
            world
                .resource_mut::<NextState<GameState>>()
                .set(GameState::GameOver);
        }
        12 => {
            world.resource_mut::<GameResult>().station = None;
            world
                .resource_mut::<NextState<GameState>>()
                .set(GameState::Playing);
        }
        _ => {}
    }
}
fn drive(world: &mut World) {
    let mut flow = world.remove_resource::<Flow>().unwrap();
    if flow.stage >= SHOTS.len() {
        world.write_message(AppExit::Success);
        world.insert_resource(flow);
        return;
    }
    let now = world.resource::<Time<Real>>().elapsed_secs_f64();
    if !flow.configured {
        configure(world, flow.stage);
        flow.configured = true;
        flow.settle_at = now + 1.0;
        println!("Preparing {}", SHOTS[flow.stage]);
    }
    if !flow.pending && now >= flow.settle_at {
        let name = SHOTS[flow.stage];
        assert_eq!(
            *world.resource::<State<GameState>>().get(),
            expected_state(flow.stage),
            "Capture stage must match the rendered screen"
        );
        if flow.stage <= 4 {
            let expected = match flow.stage {
                0 => MenuScreen::Home,
                1 => MenuScreen::Cities,
                2 => MenuScreen::Modes,
                _ => MenuScreen::Options,
            };
            assert_eq!(
                world.resource::<MenuFlow>().screen,
                expected,
                "Capture must match the requested menu surface"
            );
        }
        if matches!(flow.stage, 7 | 8) {
            assert_eq!(
                world.resource::<WeeklyProgress>().locomotive_pending,
                flow.stage == 7,
                "Capture must match the requested weekly stage"
            );
        }
        let stage = flow.stage;
        flow.pending = true;
        let target = world
            .get_resource::<OffscreenSurface>()
            .map(|target| Screenshot::image(target.0.clone()))
            .unwrap_or_else(Screenshot::primary_window);
        world.spawn(target).observe(
            move |event: On<ScreenshotCaptured>, mut flow: ResMut<Flow>| {
                let image = &event.image;
                assert!(image.width() > 0 && image.height() > 0);
                let mut illuminated = 0;
                let mut water = 0;
                for yi in 2..18 {
                    for xi in 2..30 {
                        let color = image
                            .get_color_at(xi * image.width() / 32, yi * image.height() / 20)
                            .unwrap()
                            .to_srgba();
                        illuminated +=
                            usize::from(color.red.max(color.green).max(color.blue) > 0.1);
                        water += usize::from(
                            color.blue - color.red > 0.08 && color.green - color.red > 0.04,
                        );
                    }
                }
                if illuminated == 0 || (matches!(stage, 5 | 9 | 10 | 12) && water < 10) {
                    flow.pending = false;
                    flow.retries += 1;
                    assert!(
                        flow.retries < 10,
                        "World render target was not ready for {name}"
                    );
                    return;
                }
                image
                    .clone()
                    .try_into_dynamic()
                    .unwrap()
                    .save(artifacts::path(name))
                    .unwrap();
                println!("Captured {name}: {}x{}", image.width(), image.height());
                flow.stage += 1;
                flow.retries = 0;
                flow.configured = false;
                flow.pending = false;
            },
        );
    }
    world.insert_resource(flow);
}

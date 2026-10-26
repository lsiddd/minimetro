//! Condition-driven real mouse/UI regression and stable-load rendering soak.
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
    application::session::SessionAction,
    game::{
        modes::{GameMode, ModeSelection},
        network::Network,
        passengers::PassengerDemand,
        random::SessionSeed,
        simulation::{RailLeg, Train},
        state::{GameClock, GameState},
        stations::Station,
    },
    platform::persistence::save_session,
    presentation::{
        input::PointerState, interaction::UiButton, scene::MapCamera, timelapse::Timelapse,
    },
};
use std::{io::Write, time::Duration};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Menu,
    Start,
    Playing,
    Drag,
    Extend,
    Release,
    Train,
    Pause,
    Frozen,
    Resume,
    Warmup,
    Soak,
    Capture,
    Finish,
}
#[derive(Resource)]
struct Scenario {
    stage: Stage,
    frame: u64,
    entered: u64,
    soak: u64,
    captures: usize,
    probe_pending: bool,
    endpoints: [Option<Entity>; 2],
    clock: f64,
    distance: f32,
    baseline: Option<Metrics>,
    busy: u64,
}
#[derive(Clone, Copy, Debug)]
struct Metrics {
    entities: u32,
    meshes: usize,
    materials: usize,
    images: usize,
    rss_kib: u64,
}
fn metrics(world: &World) -> Metrics {
    let rss_kib = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse().ok())
        })
        .unwrap_or(0);
    Metrics {
        entities: world.entities().len(),
        meshes: world.resource::<Assets<Mesh>>().len(),
        materials: world.resource::<Assets<ColorMaterial>>().len(),
        images: world.resource::<Assets<Image>>().len(),
        rss_kib,
    }
}
fn main() {
    let soak = std::env::args()
        .nth(1)
        .map(|s| s.parse::<u64>().expect("Positive soak frame count"))
        .unwrap_or(1800);
    assert!(soak >= 120, "At least 120 soak frames required");
    let mut app = mini_metro::build_app();
    app.insert_resource(SessionSeed(Some(
        std::env::var("MINIMETRO_SEED")
            .unwrap_or_else(|_| "42".into())
            .parse()
            .unwrap(),
    )))
    .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_nanos(
        16_666_667,
    )))
    .insert_resource(Scenario {
        stage: Stage::Menu,
        frame: 0,
        entered: 0,
        soak,
        captures: 0,
        probe_pending: false,
        endpoints: [None; 2],
        clock: 0.,
        distance: 0.,
        baseline: None,
        busy: 0,
    })
    .add_systems(PreUpdate, drive.after(InputSystems));
    // Creative mode supplies a stable city without suppressing any rendering systems.
    app.world_mut().resource_mut::<ModeSelection>().selected = GameMode::Creative;
    app.run();
}
fn enter(s: &mut Scenario, stage: Stage) {
    s.stage = stage;
    s.entered = s.frame;
    std::fs::write(
        artifacts::path("stage.txt"),
        format!("frame={} stage={stage:?}\n", s.frame),
    )
    .unwrap();
}
fn cursor(world: &mut World, position: Vec2) -> bool {
    let Some((camera, transform)) = world
        .query_filtered::<(&Camera, &GlobalTransform), With<MapCamera>>()
        .iter(world)
        .next()
    else {
        return false;
    };
    let Ok(point) = camera.world_to_viewport(transform, position.extend(0.)) else {
        return false;
    };
    let Some(mut window) = world.query::<&mut Window>().iter_mut(world).next() else {
        return false;
    };
    window.bypass_change_detection().focused = true;
    window
        .bypass_change_detection()
        .set_cursor_position(Some(point));
    true
}
fn click(world: &mut World, action: SessionAction) -> bool {
    let Some(position) = world
        .query::<(&UiButton, &GlobalTransform)>()
        .iter(world)
        .find(|(b, _)| b.action == action)
        .map(|(_, t)| t.translation().truncate())
    else {
        return false;
    };
    if !cursor(world, position) {
        return false;
    }
    world
        .resource_mut::<ButtonInput<MouseButton>>()
        .press(MouseButton::Left);
    true
}
fn capture(world: &mut World, name: &'static str, map: bool) {
    world.spawn(Screenshot::primary_window()).observe(
        move |event: On<ScreenshotCaptured>,
              mut s: ResMut<Scenario>,
              trains: Query<(&Train, &RailLeg)>,
              cameras: Query<(&Camera, &GlobalTransform), With<MapCamera>>| {
            let image = &event.image;
            image
                .clone()
                .try_into_dynamic()
                .unwrap()
                .save(artifacts::path(name))
                .unwrap();
            assert_eq!((image.width(), image.height()), (1280, 800));
            let expected = mini_metro::presentation::config::BACKGROUND.to_srgba();
            let actual = image.get_color_at(0, 0).unwrap().to_srgba();
            let background_ready = (actual.red - expected.red).abs() < 0.02
                && (actual.green - expected.green).abs() < 0.02
                && (actual.blue - expected.blue).abs() < 0.02;
            // Window/camera creation precedes the first usable GPU frame.
            // Probe completion drives readiness; a black window hits the stage deadline.
            if !map && !background_ready {
                s.probe_pending = false;
                return;
            }
            assert!(background_ready, "Unexpected background: {actual:?}");
            if map {
                let mut rails = 0;
                let mut ink = 0;
                // Region/color counts tolerate antialiasing and font rasterizer differences.
                for y in 140..660 {
                    for x in 100..1180 {
                        let c = image.get_color_at(x, y).unwrap().to_srgba();
                        if c.red > 0.65 && c.green < 0.45 && c.blue < 0.45 {
                            rails += 1;
                        }
                        if c.red < 0.3 && c.green < 0.3 && c.blue < 0.3 {
                            ink += 1;
                        }
                    }
                }
                assert!(
                    rails > 100 && ink > 50,
                    "Missing rendered tracks/stations/train: rails={rails}, ink={ink}"
                );
                let (train, leg) = trains.single().expect("One rendered train");
                let (camera, transform) = cameras.single().expect("Map camera");
                let point = camera
                    .world_to_viewport(transform, leg.path.sample(train.distance).0.extend(4.))
                    .unwrap();
                let mut vehicle_ink = 0;
                for y in (point.y as u32).saturating_sub(16)
                    ..=(point.y as u32 + 16).min(image.height() - 1)
                {
                    for x in (point.x as u32).saturating_sub(16)
                        ..=(point.x as u32 + 16).min(image.width() - 1)
                    {
                        let c = image.get_color_at(x, y).unwrap().to_srgba();
                        if c.red > 0.65 && c.green < 0.45 && c.blue < 0.45 {
                            vehicle_ink += 1;
                        }
                    }
                }
                assert!(
                    vehicle_ink > 5,
                    "Train missing at simulated position {point:?}"
                );
            }
            s.captures += 1;
        },
    );
}
fn sample(world: &mut World, s: &mut Scenario) {
    let now = metrics(world);
    let base = s.baseline.get_or_insert(now);
    let history = world.resource::<Timelapse>().frame_count();
    let pending = world.resource::<Timelapse>().pending_work();
    assert!(history <= 64);
    assert!(pending <= 3);
    if pending > 0 {
        s.busy += 120;
    } else {
        s.busy = 0;
    }
    assert!(s.busy < 1800, "Capture tasks did not drain");
    let screenshots = world.query::<&Screenshot>().iter(world).count();
    let mut log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(artifacts::path("metrics.csv"))
        .unwrap();
    writeln!(
        log,
        "{},{},{},{},{},{},{},{},{}",
        s.frame,
        now.entities,
        now.meshes,
        now.materials,
        now.images,
        now.rss_kib,
        history,
        pending,
        screenshots
    )
    .unwrap();
    save_session(world, &artifacts::path("state.ron")).expect("Diagnostic session snapshot");
    assert!(
        now.entities <= base.entities + 32,
        "Entity growth: {base:?} -> {now:?}"
    );
    assert!(
        now.meshes <= base.meshes + 16,
        "Mesh growth: {base:?} -> {now:?}"
    );
    assert!(
        now.materials <= base.materials + 16,
        "Material growth: {base:?} -> {now:?}"
    );
    assert!(
        now.images <= base.images + 8,
        "Image growth: {base:?} -> {now:?}"
    );
    let limit = std::env::var("MINIMETRO_MAX_RSS_GROWTH_MIB")
        .map(|s| s.parse::<u64>().expect("MiB budget"))
        .unwrap_or(192)
        * 1024;
    assert!(
        now.rss_kib <= base.rss_kib + limit,
        "RSS growth exceeds budget: {base:?} -> {now:?}"
    );
    assert!(screenshots <= 3, "Screenshot requests accumulating");
}
fn drive(world: &mut World) {
    world.resource_scope(|world, mut scenario: Mut<Scenario>| advance(world, &mut scenario));
}

fn advance(world: &mut World, s: &mut Scenario) {
    s.frame += 1;
    let age = s.frame - s.entered;
    if !matches!(s.stage, Stage::Warmup | Stage::Soak | Stage::Frozen) {
        assert!(
            age < 900,
            "Timed out waiting at {:?}, frame {}",
            s.stage,
            s.frame
        );
    }
    let state = *world.resource::<State<GameState>>().get();
    match s.stage {
        Stage::Menu => {
            if s.captures == 1 {
                enter(s, Stage::Start);
                return;
            }
            if state == GameState::Menu
                && !s.probe_pending
                && world
                    .query::<(&Text2d, &TextColor)>()
                    .iter(world)
                    .any(|(text, color)| text.0 == "JOGAR" && color.0.alpha() >= 0.95)
                && world
                    .query::<&UiButton>()
                    .iter(world)
                    .any(|b| b.action == SessionAction::NewGame)
                && world
                    .query_filtered::<&Camera, With<MapCamera>>()
                    .iter(world)
                    .any(|c| c.logical_viewport_size().is_some())
            {
                capture(world, "menu.png", false);
                s.probe_pending = true;
            }
        }
        Stage::Start if s.captures == 1 => {
            if click(world, SessionAction::NewGame) {
                enter(s, Stage::Playing);
            }
        }
        Stage::Playing => {
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .release(MouseButton::Left);
            if state == GameState::Playing {
                world.resource_mut::<PassengerDemand>().enabled = false;
                let mut stations = world
                    .query::<(Entity, &Station)>()
                    .iter(world)
                    .map(|(id, st)| (id, st.position))
                    .collect::<Vec<_>>();
                stations.sort_by_key(|(id, _)| id.to_bits());
                if stations.len() == 3 {
                    // Select the shortest pair to keep the entire route in the central pixel region.
                    let (a, b) = [(0, 1), (0, 2), (1, 2)]
                        .into_iter()
                        .min_by(|(a, b), (c, d)| {
                            stations[*a]
                                .1
                                .distance(stations[*b].1)
                                .total_cmp(&stations[*c].1.distance(stations[*d].1))
                        })
                        .unwrap();
                    s.endpoints = [Some(stations[a].0), Some(stations[b].0)];
                    if cursor(world, stations[a].1) {
                        enter(s, Stage::Drag);
                    }
                }
            }
        }
        Stage::Drag => {
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .press(MouseButton::Left);
            if world.resource::<PointerState>().draft.is_some() {
                enter(s, Stage::Extend);
            }
        }
        Stage::Extend => {
            let position = world
                .get::<Station>(s.endpoints[1].unwrap())
                .unwrap()
                .position;
            cursor(world, position);
            if world
                .resource::<PointerState>()
                .draft
                .as_ref()
                .is_some_and(|d| d.route.stops.len() == 2)
            {
                enter(s, Stage::Release);
            }
        }
        Stage::Release => {
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .release(MouseButton::Left);
            if world.resource::<Network>().lines[0].stops.len() == 2 {
                enter(s, Stage::Train);
            }
        }
        Stage::Train => {
            if world
                .query::<(&Train, &RailLeg)>()
                .iter(world)
                .any(|(t, leg)| {
                    t.distance > leg.path.length * 0.4 && t.distance < leg.path.length * 0.8
                })
                && click(world, SessionAction::Pause)
            {
                enter(s, Stage::Pause);
            }
        }
        Stage::Pause => {
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .release(MouseButton::Left);
            if state == GameState::Paused
                && world
                    .query::<(&Text2d, &TextColor)>()
                    .iter(world)
                    .any(|(text, color)| text.0 == "PAUSA" && color.0.alpha() >= 0.95)
            {
                s.clock = world.resource::<GameClock>().elapsed;
                s.distance = world.query::<&Train>().iter(world).next().unwrap().distance;
                capture(world, "paused.png", true);
                enter(s, Stage::Frozen);
            }
        }
        Stage::Frozen => {
            assert_eq!(world.resource::<GameClock>().elapsed, s.clock);
            assert_eq!(
                world.query::<&Train>().iter(world).next().unwrap().distance,
                s.distance
            );
            if age >= 60 && s.captures == 2 {
                enter(s, Stage::Resume);
            }
        }
        Stage::Resume => {
            if click(world, SessionAction::Resume) {
                enter(s, Stage::Warmup);
            }
        }
        Stage::Warmup => {
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .release(MouseButton::Left);
            if state == GameState::Playing && age >= 600 {
                assert!(world.resource::<GameClock>().elapsed > s.clock);
                std::fs::write(
                    artifacts::path("metrics.csv"),
                    "frame,entities,meshes,materials,images,rss_kib,history,pending,screenshots\n",
                )
                .unwrap();
                sample(world, s);
                enter(s, Stage::Soak);
            }
        }
        Stage::Soak => {
            assert_eq!(state, GameState::Playing);
            assert_eq!(world.query::<&Station>().iter(world).count(), 3);
            assert_eq!(world.query::<&Train>().iter(world).count(), 1);
            for (t, leg) in world.query::<(&Train, &RailLeg)>().iter(world) {
                assert!(t.distance.is_finite() && leg.path.length.is_finite());
            }
            if age.is_multiple_of(120) {
                sample(world, s);
            }
            if age >= s.soak {
                capture(world, "final.png", true);
                enter(s, Stage::Capture);
            }
        }
        Stage::Capture if s.captures == 3 && world.resource::<Timelapse>().pending_work() == 0 => {
            enter(s, Stage::Finish)
        }
        Stage::Finish => {
            println!(
                "Verified condition-driven Play, route drag, moving train, pause/resume, pixels and {} stable rendering frames",
                s.soak
            );
            world.write_message(AppExit::Success);
        }
        _ => {}
    }
}

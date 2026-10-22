//! Session actions are shared by keyboard shortcuts and on-screen buttons.
use crate::{
    fleet::{Fleet, FleetCommand},
    input::{MapTool, PointerState},
    interchanges::{InterchangeStock, InterchangeUsage},
    network::Network,
    passengers::{PassengerDemand, PassengerStats},
    pathfinding::Routing,
    progression::WeeklyProgress,
    simulation::Train,
    state::{GameClock, GameResult, GameState},
    stations::{CityGenerator, Station, initial_stations},
    terrain::TunnelBudget,
};
use bevy::{ecs::system::SystemParam, prelude::*};

#[derive(Message, Component, Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionAction {
    NewGame,
    NextMap,
    PreviousMap,
    NextMode,
    ContinueEndless,
    Resume,
    Pause,
    Menu,
    ToggleSpeed,
    ToggleAudio,
    ToggleNight,
    TakePhoto,
    ExportTimelapse,
    ToggleLineColors,
    OpenGuide,
    OpenStatistics,
    CloseStatistics,
    NextStatistic,
    PreviousStatistic,
    ToggleStatistic(crate::statistics::GraphMetric),
    CloseGuide,
    GuidePage(bool),
    ChooseUpgrade(usize),
    DeployTrain,
    AttachCarriage,
    RecallTrain,
    PlaceInterchange,
    CreativeTool,
    CreativeShape,
    CreativeDemand,
}
#[derive(Resource, Default)]
pub struct SessionStatus {
    pub started: bool,
}

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SessionActionsSet;

pub struct SessionPlugin;
impl Plugin for SessionPlugin {
    fn build(&self, app: &mut App) {
        app.add_message::<SessionAction>()
            .init_resource::<SessionStatus>()
            .init_resource::<crate::statistics::SessionHistory>()
            .init_resource::<crate::statistics::StatisticsView>()
            .init_resource::<crate::records::Records>()
            .init_resource::<crate::photo::Photo>()
            .init_resource::<crate::guide::Guide>()
            .init_resource::<crate::appearance::Appearance>()
            .init_resource::<crate::audio::AudioSettings>()
            .init_resource::<crate::creative::CreativeEditor>()
            .init_resource::<crate::maps::MapSelection>()
            .init_resource::<crate::terrain::Terrain>()
            .init_resource::<crate::vehicle_input::VehicleDragState>()
            .init_resource::<TunnelBudget>()
            .init_resource::<Fleet>()
            .init_resource::<WeeklyProgress>()
            .init_resource::<InterchangeStock>()
            .init_resource::<InterchangeUsage>()
            .add_message::<FleetCommand>()
            .add_systems(
                Update,
                (keyboard_actions, apply_actions)
                    .chain()
                    .in_set(SessionActionsSet)
                    .before(crate::input::MapInputSet),
            );
    }
}
fn keyboard_actions(
    keys: Res<ButtonInput<KeyCode>>,
    state: Res<State<GameState>>,
    pointer: (
        Res<PointerState>,
        Res<crate::vehicle_input::VehicleDragState>,
        Res<crate::creative::CreativeEditor>,
        Res<crate::statistics::StatisticsView>,
    ),
    status: Res<SessionStatus>,
    result: Res<GameResult>,
    weekly: Res<WeeklyProgress>,
    mut actions: MessageWriter<SessionAction>,
) {
    let (pointer, vehicle_drag, editor, statistics_view) = pointer;
    if keys.just_pressed(KeyCode::F12) {
        actions.write(SessionAction::TakePhoto);
        return;
    }
    if keys.just_pressed(KeyCode::F11) {
        actions.write(SessionAction::ExportTimelapse);
        return;
    }
    if keys.just_pressed(KeyCode::KeyB) {
        actions.write(SessionAction::ToggleLineColors);
        return;
    }
    if keys.just_pressed(KeyCode::KeyN) {
        actions.write(SessionAction::ToggleNight);
        return;
    }
    if keys.just_pressed(KeyCode::KeyM) {
        actions.write(SessionAction::ToggleAudio);
        return;
    }
    if *state.get() == GameState::Menu && weekly.offers.is_none() {
        if keys.just_pressed(KeyCode::ArrowLeft) {
            actions.write(SessionAction::PreviousMap);
            return;
        }
        if keys.just_pressed(KeyCode::ArrowRight) {
            actions.write(SessionAction::NextMap);
            return;
        }
    }
    if *state.get() == GameState::Statistics {
        if keys.just_pressed(KeyCode::Escape)
            || keys.just_pressed(KeyCode::KeyG)
            || keys.just_pressed(KeyCode::Enter)
        {
            actions.write(SessionAction::CloseStatistics);
        } else if keys.just_pressed(KeyCode::ArrowRight) {
            actions.write(SessionAction::NextStatistic);
        } else if keys.just_pressed(KeyCode::ArrowLeft) {
            actions.write(SessionAction::PreviousStatistic);
        } else if keys.just_pressed(KeyCode::Space) {
            actions.write(SessionAction::ToggleStatistic(statistics_view.metric));
        }
        return;
    }
    if keys.just_pressed(KeyCode::KeyG) && weekly.offers.is_none() {
        actions.write(SessionAction::OpenStatistics);
        return;
    }
    if *state.get() == GameState::Guide {
        let action = if keys.just_pressed(KeyCode::Escape)
            || keys.just_pressed(KeyCode::KeyH)
            || keys.just_pressed(KeyCode::F1)
        {
            Some(SessionAction::CloseGuide)
        } else if keys.just_pressed(KeyCode::ArrowRight) || keys.just_pressed(KeyCode::Enter) {
            Some(SessionAction::GuidePage(true))
        } else if keys.just_pressed(KeyCode::ArrowLeft) {
            Some(SessionAction::GuidePage(false))
        } else {
            None
        };
        if let Some(action) = action {
            actions.write(action);
        }
        return;
    }
    if (keys.just_pressed(KeyCode::KeyH) || keys.just_pressed(KeyCode::F1))
        && weekly.offers.is_none()
    {
        actions.write(SessionAction::OpenGuide);
        return;
    }
    if weekly.offers.is_some() && !matches!(state.get(), GameState::Upgrade | GameState::Menu) {
        return;
    }
    let action = if *state.get() == GameState::Upgrade
        && (keys.just_pressed(KeyCode::Digit1) || keys.just_pressed(KeyCode::Digit2))
    {
        Some(SessionAction::ChooseUpgrade(
            if keys.just_pressed(KeyCode::Digit1) {
                0
            } else {
                1
            },
        ))
    } else if matches!(state.get(), GameState::Playing | GameState::Paused)
        && keys.just_pressed(KeyCode::KeyI)
    {
        Some(SessionAction::PlaceInterchange)
    } else if matches!(state.get(), GameState::Playing | GameState::Paused)
        && keys.just_pressed(KeyCode::KeyL)
    {
        Some(SessionAction::DeployTrain)
    } else if matches!(state.get(), GameState::Playing | GameState::Paused)
        && keys.just_pressed(KeyCode::KeyC)
    {
        Some(SessionAction::AttachCarriage)
    } else if matches!(state.get(), GameState::Playing | GameState::Paused)
        && keys.just_pressed(KeyCode::KeyX)
    {
        Some(SessionAction::RecallTrain)
    } else if keys.just_pressed(KeyCode::Enter) {
        Some(match state.get() {
            GameState::Menu if status.started && result.station.is_none() => SessionAction::Resume,
            GameState::Menu | GameState::GameOver => SessionAction::NewGame,
            GameState::Paused => SessionAction::Resume,
            GameState::Playing => SessionAction::Pause,
            GameState::Upgrade => SessionAction::ChooseUpgrade(0),
            GameState::Guide => SessionAction::CloseGuide,
            GameState::Statistics => SessionAction::CloseStatistics,
            GameState::Photo => SessionAction::TakePhoto,
        })
    } else if keys.just_pressed(KeyCode::Space) {
        match state.get() {
            GameState::Playing => Some(SessionAction::Pause),
            GameState::Paused => Some(SessionAction::Resume),
            _ => None,
        }
    } else if keys.just_pressed(KeyCode::Escape)
        && pointer.draft.is_none()
        && !pointer.highlight_line
        && pointer.tool == MapTool::Routes
        && vehicle_drag.drag.is_none()
        && editor.tool == crate::creative::EditorTool::Routes
    {
        match state.get() {
            GameState::Playing => Some(SessionAction::Pause),
            GameState::Paused => Some(SessionAction::Resume),
            GameState::GameOver => Some(SessionAction::Menu),
            _ => None,
        }
    } else if keys.just_pressed(KeyCode::KeyR)
        && matches!(state.get(), GameState::Paused | GameState::GameOver)
    {
        Some(SessionAction::NewGame)
    } else if keys.just_pressed(KeyCode::Tab)
        && matches!(state.get(), GameState::Playing | GameState::Paused)
    {
        Some(SessionAction::ToggleSpeed)
    } else {
        None
    };
    if let Some(action) = action {
        actions.write(action);
    }
}
#[derive(SystemParam)]
struct SessionResources<'w> {
    timelapse: Option<ResMut<'w, crate::timelapse::Timelapse>>,
    records: ResMut<'w, crate::records::Records>,
    history: ResMut<'w, crate::statistics::SessionHistory>,
    statistics_view: ResMut<'w, crate::statistics::StatisticsView>,
    guide: ResMut<'w, crate::guide::Guide>,
    network: ResMut<'w, Network>,
    maps: ResMut<'w, crate::maps::MapSelection>,
    modes: ResMut<'w, crate::modes::ModeSelection>,
    efficiency: ResMut<'w, crate::modes::Efficiency>,
    editor: ResMut<'w, crate::creative::CreativeEditor>,
    audio: ResMut<'w, crate::audio::AudioSettings>,
    appearance: ResMut<'w, crate::appearance::Appearance>,
    terrain: ResMut<'w, crate::terrain::Terrain>,
    pointer: ResMut<'w, PointerState>,
    generator: ResMut<'w, CityGenerator>,
    demand: ResMut<'w, PassengerDemand>,
    stats: ResMut<'w, PassengerStats>,
    routing: ResMut<'w, Routing>,
    clock: ResMut<'w, GameClock>,
    result: ResMut<'w, GameResult>,
    status: ResMut<'w, SessionStatus>,
    time: ResMut<'w, Time<Virtual>>,
    tunnels: ResMut<'w, TunnelBudget>,
    fleet: ResMut<'w, Fleet>,
    weekly: ResMut<'w, WeeklyProgress>,
    interchanges: ResMut<'w, InterchangeStock>,
    vehicle_drag: ResMut<'w, crate::vehicle_input::VehicleDragState>,
    interchange_usage: Res<'w, InterchangeUsage>,
}
type SessionEntities = Or<(With<Station>, With<Train>)>;

fn apply_actions(
    mut actions: MessageReader<SessionAction>,
    state: Res<State<GameState>>,
    mut next: ResMut<NextState<GameState>>,
    mut resources: SessionResources,
    entities: Query<Entity, SessionEntities>,
    mut commands: Commands,
    mut fleet_commands: MessageWriter<FleetCommand>,
) {
    // Keyboard and pointer actions may request the same restart before deferred
    // despawns and initial station creation have been applied.
    let mut restarted = false;
    for action in actions.read() {
        if *state.get() == GameState::Photo {
            continue;
        }
        if resources.weekly.offers.is_some()
            && !matches!(
                action,
                SessionAction::ChooseUpgrade(_)
                    | SessionAction::Resume
                    | SessionAction::NewGame
                    | SessionAction::ToggleAudio
                    | SessionAction::ToggleNight
                    | SessionAction::ToggleLineColors
            )
        {
            continue;
        }
        if *state.get() == GameState::Statistics
            && !matches!(
                action,
                SessionAction::CloseStatistics
                    | SessionAction::NextStatistic
                    | SessionAction::PreviousStatistic
                    | SessionAction::ToggleStatistic(_)
                    | SessionAction::ToggleAudio
                    | SessionAction::ToggleNight
                    | SessionAction::ToggleLineColors
            )
        {
            continue;
        }
        if *state.get() == GameState::Guide
            && !matches!(
                action,
                SessionAction::CloseGuide
                    | SessionAction::GuidePage(_)
                    | SessionAction::ToggleAudio
                    | SessionAction::ToggleNight
                    | SessionAction::ToggleLineColors
            )
        {
            continue;
        }
        match action {
            SessionAction::ToggleStatistic(metric) if *state.get() == GameState::Statistics => {
                resources.statistics_view.metric = *metric;
                let index = metric.index();
                resources.statistics_view.enabled[index] =
                    !resources.statistics_view.enabled[index];
            }
            SessionAction::NextStatistic
                if matches!(state.get(), GameState::Statistics | GameState::GameOver) =>
            {
                resources.statistics_view.metric = resources.statistics_view.metric.next();
            }
            SessionAction::PreviousStatistic
                if matches!(state.get(), GameState::Statistics | GameState::GameOver) =>
            {
                resources.statistics_view.metric = resources.statistics_view.metric.previous();
            }
            SessionAction::OpenStatistics
                if resources.status.started
                    && matches!(
                        state.get(),
                        GameState::Playing | GameState::Paused | GameState::GameOver
                    ) =>
            {
                resources.statistics_view.return_to = resources.result.return_state(*state.get());
                resources.pointer.draft = None;
                resources.pointer.tool = MapTool::Routes;
                *resources.vehicle_drag = default();
                next.set(GameState::Statistics);
            }
            SessionAction::CloseStatistics if *state.get() == GameState::Statistics => {
                next.set(resources.statistics_view.return_to);
            }
            SessionAction::OpenGuide
                if matches!(
                    state.get(),
                    GameState::Menu | GameState::Playing | GameState::Paused | GameState::GameOver
                ) =>
            {
                resources.guide.page = 0;
                resources.guide.return_to = resources.result.return_state(*state.get());
                resources.pointer.draft = None;
                resources.pointer.tool = MapTool::Routes;
                *resources.vehicle_drag = default();
                next.set(GameState::Guide);
            }
            SessionAction::CloseGuide if *state.get() == GameState::Guide => {
                next.set(resources.guide.return_to)
            }
            SessionAction::GuidePage(forward) if *state.get() == GameState::Guide => {
                let page = resources.guide.page;
                resources.guide.page = if *forward {
                    (page + 1).min(crate::guide::PAGES.len() - 1)
                } else {
                    page.saturating_sub(1)
                };
            }
            SessionAction::ToggleLineColors => {
                resources.appearance.alternative_lines = !resources.appearance.alternative_lines
            }
            SessionAction::ToggleNight => resources.appearance.night = !resources.appearance.night,
            SessionAction::ToggleAudio => resources.audio.enabled = !resources.audio.enabled,
            SessionAction::NextMode if *state.get() == GameState::Menu => {
                resources.modes.selected = resources.modes.selected.next();
            }
            SessionAction::ContinueEndless if *state.get() == GameState::GameOver => {
                resources.records.submit(
                    resources.maps.active,
                    resources.modes.active,
                    resources.stats.delivered,
                );
                resources.modes.active = crate::modes::GameMode::Endless;
                resources.modes.selected = crate::modes::GameMode::Endless;
                *resources.result = default();
                next.set(GameState::Playing);
            }
            SessionAction::PreviousMap if *state.get() == GameState::Menu => {
                resources.maps.selected = resources.maps.selected.previous();
            }
            SessionAction::NextMap if *state.get() == GameState::Menu => {
                resources.maps.selected = resources.maps.selected.next();
            }
            SessionAction::NewGame if !restarted => {
                restarted = true;
                // FixedUpdate may have delivered passengers earlier in this same
                // frame. Commit that score before resetting or changing its owner.
                resources.records.submit(
                    resources.maps.active,
                    resources.modes.active,
                    resources.stats.delivered,
                );
                resources.modes.active = resources.modes.selected;
                *resources.efficiency = default();
                resources.maps.active = resources.maps.selected;
                *resources.terrain = resources.maps.active.terrain();
                for e in &entities {
                    commands.entity(e).despawn();
                }
                *resources.network = default();
                resources.tunnels.total = resources.maps.active.rules().initial_tunnels;
                *resources.fleet = default();
                *resources.weekly = default();
                *resources.interchanges = default();
                *resources.pointer = default();
                *resources.vehicle_drag = default();
                *resources.generator = default();
                *resources.demand = default();
                *resources.stats = default();
                *resources.history = default();
                if let Some(timelapse) = &mut resources.timelapse {
                    timelapse.reset();
                }
                *resources.routing = default();
                *resources.clock = default();
                *resources.result = default();
                *resources.editor = default();
                if resources.modes.active == crate::modes::GameMode::Creative {
                    resources.network.unlocked = 7;
                    resources.fleet.locomotives = crate::creative::UNLIMITED;
                    resources.fleet.carriages = crate::creative::UNLIMITED;
                    resources.tunnels.total = crate::creative::UNLIMITED;
                    resources.interchanges.total = crate::creative::UNLIMITED;
                }
                resources.status.started = true;
                resources.time.set_relative_speed(1.0);
                commands.run_system_cached(initial_stations);
                next.set(GameState::Playing);
            }
            SessionAction::Pause
                if *state.get() == GameState::Playing && resources.result.station.is_none() =>
            {
                resources.pointer.draft = None;
                next.set(GameState::Paused);
            }
            SessionAction::Resume
                if matches!(state.get(), GameState::Paused | GameState::Menu)
                    && resources.status.started
                    && resources.result.station.is_none() =>
            {
                next.set(if resources.weekly.offers.is_some() {
                    GameState::Upgrade
                } else {
                    GameState::Playing
                });
            }
            SessionAction::Menu => {
                *resources.vehicle_drag = default();
                resources.pointer.draft = None;
                resources.pointer.tool = MapTool::Routes;
                next.set(GameState::Menu);
            }
            SessionAction::ToggleSpeed
                if matches!(state.get(), GameState::Playing | GameState::Paused) =>
            {
                let speed = if resources.time.relative_speed() > 1.0 {
                    1.0
                } else {
                    2.0
                };
                resources.time.set_relative_speed(speed);
            }
            SessionAction::ChooseUpgrade(index) if *state.get() == GameState::Upgrade => {
                let SessionResources {
                    weekly,
                    fleet,
                    network,
                    tunnels,
                    interchanges,
                    ..
                } = &mut resources;
                if weekly.choose(*index, fleet, network, tunnels, interchanges) {
                    resources.pointer.tool = MapTool::Routes;
                    resources.pointer.draft = None;
                    resources.pointer.error = None;
                    next.set(GameState::Playing);
                }
            }
            SessionAction::DeployTrain
                if matches!(state.get(), GameState::Playing | GameState::Paused) =>
            {
                fleet_commands.write(FleetCommand::Deploy(resources.network.selected));
            }
            SessionAction::AttachCarriage
                if matches!(state.get(), GameState::Playing | GameState::Paused) =>
            {
                fleet_commands.write(FleetCommand::Attach(resources.network.selected));
            }
            SessionAction::RecallTrain
                if matches!(state.get(), GameState::Playing | GameState::Paused) =>
            {
                fleet_commands.write(FleetCommand::Recall(resources.network.selected));
            }
            SessionAction::CreativeTool
            | SessionAction::CreativeShape
            | SessionAction::CreativeDemand
                if resources.modes.active == crate::modes::GameMode::Creative
                    && matches!(state.get(), GameState::Playing | GameState::Paused) =>
            {
                match action {
                    SessionAction::CreativeTool => {
                        resources.editor.tool = resources.editor.tool.next()
                    }
                    SessionAction::CreativeShape => {
                        let index = crate::stations::Shape::ALL
                            .iter()
                            .position(|shape| *shape == resources.editor.shape)
                            .unwrap();
                        resources.editor.shape = crate::stations::Shape::ALL[(index + 1) % 10];
                    }
                    _ => resources.demand.enabled = !resources.demand.enabled,
                }
                resources.editor.notice.clear();
                resources.pointer.draft = None;
                resources.pointer.hovered = None;
                resources.pointer.tool = MapTool::Routes;
                *resources.vehicle_drag = default();
            }
            SessionAction::PlaceInterchange
                if matches!(state.get(), GameState::Playing | GameState::Paused)
                    && resources.interchange_usage.free > 0 =>
            {
                resources.editor.tool = crate::creative::EditorTool::Routes;
                resources.pointer.draft = None;
                resources.pointer.error = None;
                resources.pointer.tool = if resources.pointer.tool == MapTool::Interchange {
                    MapTool::Routes
                } else {
                    MapTool::Interchange
                };
            }
            _ => {}
        }
    }
}

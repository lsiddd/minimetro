//! Pointer projection and route editing controls.
use crate::{
    game::{
        network::{Draft, Network},
        state::GameState,
        stations::STATION_RADIUS,
        terrain::{RouteEnvironment, TunnelError},
    },
    presentation::scene::MapCamera,
};
use bevy::prelude::*;
use bevy::window::PrimaryWindow;

/// Hit-test the rounded visible track; the selected colour wins overlapping ties.
pub fn rail_segment_at(
    network: &Network,
    position: Vec2,
    station_position: impl Fn(Entity) -> Option<Vec2>,
) -> Option<(usize, usize)> {
    rail_segment_at_with_tolerance(network, position, station_position, 11.)
}
fn rail_segment_at_with_tolerance(
    network: &Network,
    position: Vec2,
    station_position: impl Fn(Entity) -> Option<Vec2>,
    tolerance: f32,
) -> Option<(usize, usize)> {
    if !position.is_finite() {
        return None;
    }
    let mut best: Option<(usize, usize, f32)> = None;
    for (index, line) in network.lines.iter().enumerate().take(network.unlocked) {
        let edges = if line.closed {
            line.stops.len()
        } else {
            line.stops.len().saturating_sub(1)
        };
        for edge in 0..edges {
            let Some(path) = crate::game::tracks::path_for(
                network,
                index,
                line.stops[edge],
                line.stops[(edge + 1) % line.stops.len()],
                &station_position,
            ) else {
                continue;
            };
            let (distance, error) = path.project(position);
            if error > tolerance || distance < 24. || path.length() - distance < 24. {
                continue;
            }
            let replace = best.is_none_or(|(old, _, previous)| {
                error < previous - 0.5
                    || ((error - previous).abs() <= 0.5
                        && index == network.selected
                        && old != network.selected)
            });
            if replace {
                best = Some((index, edge, error));
            }
        }
    }
    best.map(|(line, edge, _)| (line, edge))
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum MapTool {
    #[default]
    Routes,
    Interchange,
}

#[derive(Resource, Default)]
pub struct PointerState {
    pub position: Option<Vec2>,
    pub tool: MapTool,
    pub hovered: Option<Entity>,
    pub highlight_line: bool,
    pub draft: Option<Draft>,
    pub error: Option<TunnelError>,
}

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MapInputSet;

#[cfg(test)]
#[path = "input/route_tests.rs"]
mod route_tests;

/// Explicitly choosing an unused colour permits a branch at a shared station.
/// Otherwise, grabbing a terminal station edits the line that actually ends
/// there, regardless of the colour used by the preceding gesture.
fn station_draft(network: &Network, station: Entity, explicit_colour: bool) -> Option<Draft> {
    let selected = network.selected;
    if explicit_colour
        && let Some(draft) = Draft::begin(selected, &network.lines[selected], station)
    {
        return Some(draft);
    }
    let candidates =
        std::iter::once(selected).chain((0..network.unlocked).filter(|i| *i != selected));
    for line in candidates.clone() {
        let route = &network.lines[line];
        if !route.stops.is_empty()
            && let Some(draft) = Draft::begin(line, route, station)
        {
            return Some(draft);
        }
    }
    candidates
        .filter(|i| network.lines[*i].stops.is_empty())
        .find_map(|line| Draft::begin(line, &network.lines[line], station))
}

/// Route and vehicle input must agree about which gesture belongs to a station.
pub(crate) fn station_hit_radius(interchange: bool, units_per_pixel: f32) -> f32 {
    (STATION_RADIUS * if interchange { 1.5 } else { 1. } + 8.).max(22. * units_per_pixel)
}

pub struct MapInputPlugin;
impl Plugin for MapInputPlugin {
    fn build(&self, app: &mut App) {
        app.add_message::<crate::application::audio::InteractionCue>()
            .init_resource::<crate::presentation::view::MapView>()
            .init_resource::<PointerState>()
            .init_resource::<crate::presentation::layout::HudLayout>()
            .add_systems(PreUpdate, crate::presentation::layout::update_layout)
            .add_systems(PreUpdate, touch_pointer.after(bevy::input::InputSystems))
            .add_systems(
                Update,
                cancel_inactive_draft
                    .before(crate::presentation::keyboard::KeyboardActionsSet)
                    .before(crate::application::session::SessionActionsSet)
                    .before(MapInputSet),
            );
        app.add_systems(
            Update,
            edit_routes.in_set(MapInputSet).run_if(
                |state: crate::game::state::CommandState,
                 weekly: Option<Res<crate::game::progression::WeeklyProgress>>,
                 result: Option<Res<crate::game::state::GameResult>>| {
                    matches!(state.get(), GameState::Playing | GameState::Paused)
                        && weekly.is_none_or(|w| w.offers.is_none())
                        && result.is_none_or(|result| result.station.is_none())
                },
            ),
        );
    }
}

fn cancel_inactive_draft(
    state: crate::game::state::CommandState,
    weekly: Option<Res<crate::game::progression::WeeklyProgress>>,
    result: Option<Res<crate::game::state::GameResult>>,
    mut pointer: ResMut<PointerState>,
) {
    let inactive = !matches!(state.get(), GameState::Playing | GameState::Paused)
        || weekly.is_some_and(|weekly| weekly.offers.is_some())
        || result.is_some_and(|result| result.station.is_some());
    if inactive
        && (pointer.draft.is_some()
            || pointer.error.is_some()
            || pointer.tool != MapTool::Routes
            || pointer.highlight_line)
    {
        pointer.draft = None;
        pointer.error = None;
        pointer.tool = MapTool::Routes;
        pointer.highlight_line = false;
    }
}

type RouteEditContext<'w, 's> = (
    Res<'w, crate::presentation::view::MapView>,
    RouteEnvironment<'w, 's>,
    MessageWriter<'w, crate::game::interchanges::InstallInterchange>,
    Res<'w, crate::presentation::vehicle_input::VehicleDragState>,
    Res<'w, crate::game::modes::ModeSelection>,
    Res<'w, crate::game::creative::CreativeEditor>,
    Res<'w, crate::presentation::layout::HudLayout>,
    MessageWriter<'w, crate::application::audio::InteractionCue>,
);
fn edit_routes(
    window: Single<&Window, With<PrimaryWindow>>,
    camera: Single<(&Camera, &GlobalTransform), With<MapCamera>>,
    environment: RouteEditContext,
    mouse: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    mut pointer: ResMut<PointerState>,
    mut network: ResMut<Network>,
) {
    let (view, environment, mut facility_requests, vehicles, mode, editor, layout, mut cues) =
        environment;
    if mode.active == crate::game::modes::GameMode::Creative
        && editor.tool != crate::game::creative::EditorTool::Routes
    {
        pointer.draft = None;
        pointer.highlight_line = false;
        return;
    }
    if vehicles.consumed || vehicles.drag.is_some() {
        pointer.tool = MapTool::Routes;
        pointer.draft = None;
        pointer.highlight_line = false;
        return;
    }
    let (camera, transform) = *camera;
    let previous = pointer.position;
    let units_per_pixel = world_units_per_pixel(camera, transform);
    let position = window
        .cursor_position()
        .and_then(|p| camera.viewport_to_world_2d(transform, p).ok());
    let hovered = position.and_then(|p| {
        environment
            .stations
            .iter()
            .filter_map(|(e, s)| {
                let d = s.position.distance(p);
                (d < station_hit_radius(environment.facilities.contains(e), units_per_pixel))
                    .then_some((e, d))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.to_bits().cmp(&b.0.to_bits())))
            .map(|(e, _)| e)
    });

    if pointer.position != position {
        pointer.position = position;
    }
    if pointer.hovered != hovered {
        pointer.hovered = hovered;
    }

    if pointer.position.is_none() && (pointer.draft.is_some() || pointer.error.is_some()) {
        pointer.draft = None;
        pointer.error = None;
    }
    if keys.just_pressed(KeyCode::Escape) || !window.focused {
        if pointer.draft.is_some() {
            cues.write(crate::application::audio::InteractionCue(
                crate::application::audio::AudioCue::Cancel,
            ));
        }
        pointer.highlight_line = false;
        pointer.draft = None;
        pointer.error = None;
        pointer.tool = MapTool::Routes;
        return;
    }
    if pointer.highlight_line && pointer.tool != MapTool::Routes {
        pointer.highlight_line = false;
    }
    for (index, key) in [
        KeyCode::Digit1,
        KeyCode::Digit2,
        KeyCode::Digit3,
        KeyCode::Digit4,
        KeyCode::Digit5,
        KeyCode::Digit6,
        KeyCode::Digit7,
    ]
    .into_iter()
    .enumerate()
    {
        if keys.just_pressed(key) && index < network.unlocked {
            network.selected = index;
            pointer.highlight_line = true;
            pointer.tool = MapTool::Routes;
            pointer.draft = None;
            pointer.error = None;
        }
    }
    if keys.just_pressed(KeyCode::Backspace) {
        pointer.highlight_line = false;
        pointer.tool = MapTool::Routes;
        let selected = network.selected;
        network.replace_line(selected, default(), mode.active);
        pointer.error = None;
        pointer.draft = None;
    }
    if mouse.just_pressed(MouseButton::Right) && pointer.tool == MapTool::Interchange {
        pointer.tool = MapTool::Routes;
        return;
    }
    if mouse.just_pressed(MouseButton::Right) {
        if pointer.draft.is_some() {
            cues.write(crate::application::audio::InteractionCue(
                crate::application::audio::AudioCue::Cancel,
            ));
        }
        pointer.highlight_line = false;
        pointer.draft = None;
        pointer.error = None;
        if let Some(station) = pointer.hovered {
            let selected = network.selected;
            let mut line = network.lines[selected].clone();
            line.stops.retain(|s| *s != station);
            line.closed = false;
            if line.stops.len() < 2 {
                line.stops.clear();
            }
            match environment.validate(&network, selected, &line) {
                Ok(()) => {
                    network.replace_line(selected, line, mode.active);
                    pointer.error = None;
                }
                Err(error) => pointer.error = Some(error),
            }
        }
        return;
    }
    if mouse.just_pressed(MouseButton::Left) {
        let explicit_colour = pointer.highlight_line;
        pointer.highlight_line = false;
        pointer.error = None;
        if let Some(position) = pointer.position {
            for index in 0..network.unlocked {
                if (view.to_ui(position) / layout.pixel_scale)
                    .distance(layout.palette(index, network.unlocked))
                    < 22.0
                {
                    network.selected = index;
                    pointer.highlight_line = true;
                    pointer.tool = MapTool::Routes;
                    pointer.draft = None;
                    return;
                }
            }
        }
        if pointer.tool == MapTool::Routes {
            let terminal = pointer.position.and_then(|point| {
                crate::game::terminals::at_with_tolerance(
                    &network,
                    point,
                    |entity| {
                        environment
                            .stations
                            .get(entity)
                            .ok()
                            .map(|(_, station)| station.position)
                    },
                    13_f32.max(22. * units_per_pixel),
                )
                // Enlarged targets may overlap at small scales. A click on a
                // station must still permit a new explicitly selected colour;
                // a click nearer the visible handle selects that handle.
                .filter(|handle| {
                    pointer.hovered.is_none_or(|entity| {
                        environment.stations.get(entity).is_ok_and(|(_, station)| {
                            point.distance_squared(handle.tip)
                                < point.distance_squared(station.position)
                        })
                    })
                })
            });
            if let Some(terminal) = terminal {
                network.selected = terminal.line;
                pointer.draft = Draft::begin(
                    terminal.line,
                    &network.lines[terminal.line],
                    terminal.station,
                );
            } else if let Some(station) = pointer.hovered {
                pointer.draft = station_draft(&network, station, explicit_colour);
                if let Some(draft) = &pointer.draft {
                    network.selected = draft.line;
                }
            } else if mode.active != crate::game::modes::GameMode::Extreme
                && let Some(position) = pointer.position
                && let Some((line, edge)) = rail_segment_at_with_tolerance(
                    &network,
                    position,
                    |entity| {
                        environment
                            .stations
                            .get(entity)
                            .ok()
                            .map(|(_, station)| station.position)
                    },
                    11_f32.max(12. * units_per_pixel),
                )
            {
                pointer.draft = Draft::begin_insert(line, &network.lines[line], edge, mode.active);
                network.selected = line;
            }
        }
    }
    if pointer.tool == MapTool::Interchange {
        if mouse.just_released(MouseButton::Left)
            && let Some(station) = pointer.hovered
        {
            facility_requests.write(crate::game::interchanges::InstallInterchange(station));
            pointer.tool = MapTool::Routes;
        }
        return;
    }
    if mouse.pressed(MouseButton::Left) || mouse.just_released(MouseButton::Left) {
        let hovered = pointer.hovered;
        let hits = if let (Some(from), Some(to)) = (
            previous.filter(|_| !mouse.just_pressed(MouseButton::Left)),
            position,
        ) {
            swept_stations(
                from,
                to,
                environment
                    .stations
                    .iter()
                    .map(|(entity, station)| (entity, station.position)),
                (STATION_RADIUS + 8.).max(22. * units_per_pixel),
            )
        } else {
            hovered.into_iter().collect()
        };
        if let Some(draft) = &mut pointer.draft {
            for station in hits {
                draft.visit_in_mode(station, &network, mode.active);
            }
        }
    }
    if let Some(draft) = &pointer.draft {
        pointer.error = environment
            .validate(&network, draft.line, &draft.route)
            .err();
    }
    if mouse.just_released(MouseButton::Left)
        && let Some(draft) = pointer.draft.take()
        && pointer.error.is_none()
    {
        draft.commit(&mut network, mode.active);
        cues.write(crate::application::audio::InteractionCue(
            crate::application::audio::AudioCue::Draw,
        ));
    }
}

/// Logical pixels are independent of both window DPI and map expansion.
pub(crate) fn world_units_per_pixel(camera: &Camera, transform: &GlobalTransform) -> f32 {
    let Some(size) = camera.logical_viewport_size() else {
        return 1.;
    };
    let (Ok(a), Ok(b)) = (
        camera.viewport_to_world_2d(transform, Vec2::ZERO),
        camera.viewport_to_world_2d(transform, Vec2::X),
    ) else {
        return 1.;
    };
    if size.x > 0. { (b - a).length() } else { 1. }
}
fn swept_stations(
    from: Vec2,
    to: Vec2,
    stations: impl Iterator<Item = (Entity, Vec2)>,
    radius: f32,
) -> Vec<Entity> {
    let delta = to - from;
    let length = delta.length_squared();
    let mut hits = stations
        .filter_map(|(entity, point)| {
            let t = if length > 0. {
                (point - from).dot(delta) / length
            } else {
                0.
            };
            if !(-0.0001..=1.0001).contains(&t) {
                return None;
            }
            (point.distance(from + delta * t.clamp(0., 1.)) <= radius).then_some((t, entity))
        })
        .collect::<Vec<_>>();
    hits.sort_by(|(ta, a), (tb, b)| ta.total_cmp(tb).then(a.to_bits().cmp(&b.to_bits())));
    hits.into_iter().map(|(_, entity)| entity).collect()
}
/// One primary touch uses the exact mouse command path. A second touch or an OS
/// cancellation aborts a draft before it can commit or reserve rolling stock.
fn touch_pointer(
    touches: Option<Res<Touches>>,
    mut window: Query<&mut Window, With<PrimaryWindow>>,
    mut mouse: ResMut<ButtonInput<MouseButton>>,
    mut pointer: ResMut<PointerState>,
    drag: Option<ResMut<crate::presentation::vehicle_input::VehicleDragState>>,
    reservations: Option<ResMut<crate::game::fleet::StockReservations>>,
    cues: Option<ResMut<Messages<crate::application::audio::InteractionCue>>>,
) {
    let Some(touches) = touches else { return };
    if touches.iter().count() > 1 || touches.iter_just_canceled().next().is_some() {
        if pointer.draft.is_some()
            && let Some(mut cues) = cues
        {
            cues.write(crate::application::audio::InteractionCue(
                crate::application::audio::AudioCue::Cancel,
            ));
        }
        pointer.draft = None;
        pointer.error = None;
        mouse.reset(MouseButton::Left);
        if let Some(mut drag) = drag {
            *drag = default();
        }
        if let Some(mut reservations) = reservations {
            *reservations = default();
        }
        return;
    }
    let touch = touches
        .iter()
        .next()
        .or_else(|| touches.iter_just_released().next());
    if let Some(touch) = touch {
        if let Ok(mut window) = window.single_mut() {
            window.set_cursor_position(Some(touch.position()));
        }
        if touches.just_pressed(touch.id()) {
            mouse.press(MouseButton::Left);
        }
        if touches.just_released(touch.id()) {
            mouse.release(MouseButton::Left);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn touch_bridge_uses_primary_pointer_and_cancels_a_second_contact_without_a_native_window() {
        use bevy::input::touch::{TouchInput, TouchPhase};
        let mut app = App::new();
        app.add_plugins((
            crate::test_support::minimal_plugins(),
            bevy::input::InputPlugin,
        ))
        .init_resource::<PointerState>()
        .init_resource::<crate::presentation::vehicle_input::VehicleDragState>()
        .init_resource::<crate::game::fleet::StockReservations>()
        .add_systems(PreUpdate, touch_pointer.after(bevy::input::InputSystems));
        // This is an ECS window component; no WindowPlugin/Winit plugin or OS
        // window is created by the headless fixture.
        let window = app
            .world_mut()
            .spawn((Window::default(), PrimaryWindow))
            .id();
        app.update();
        app.world_mut().write_message(TouchInput {
            phase: TouchPhase::Started,
            position: Vec2::new(100., 120.),
            window,
            force: None,
            id: 1,
        });
        app.update();
        assert!(
            app.world()
                .resource::<ButtonInput<MouseButton>>()
                .pressed(MouseButton::Left)
        );
        assert_eq!(
            app.world().get::<Window>(window).unwrap().cursor_position(),
            Some(Vec2::new(100., 120.))
        );
        let station = app.world_mut().spawn_empty().id();
        app.world_mut().resource_mut::<PointerState>().draft =
            Draft::begin(0, &crate::game::network::Line::default(), station);
        app.world_mut()
            .resource_mut::<crate::game::fleet::StockReservations>()
            .locomotives = 1;
        app.world_mut().write_message(TouchInput {
            phase: TouchPhase::Started,
            position: Vec2::new(200., 120.),
            window,
            force: None,
            id: 2,
        });
        app.update();
        assert!(app.world().resource::<PointerState>().draft.is_none());
        assert!(
            !app.world()
                .resource::<ButtonInput<MouseButton>>()
                .pressed(MouseButton::Left)
        );
        assert_eq!(
            app.world()
                .resource::<crate::game::fleet::StockReservations>()
                .locomotives,
            0
        );
    }
    #[test]
    fn fast_drag_visits_crossed_stations_in_travel_order() {
        let stations = [
            (Entity::from_bits(1), Vec2::new(-50., 0.)),
            (Entity::from_bits(2), Vec2::ZERO),
            (Entity::from_bits(3), Vec2::new(50., 0.)),
        ];
        assert_eq!(
            swept_stations(
                Vec2::new(-100., 0.),
                Vec2::new(100., 0.),
                stations.into_iter(),
                22.
            ),
            stations.map(|(e, _)| e)
        );
        assert_eq!(
            swept_stations(
                Vec2::new(100., 0.),
                Vec2::new(-100., 0.),
                stations.into_iter(),
                22.
            ),
            stations
                .map(|(e, _)| e)
                .into_iter()
                .rev()
                .collect::<Vec<_>>()
        );
        assert!(
            swept_stations(
                Vec2::new(-100., 30.),
                Vec2::new(100., 30.),
                stations.into_iter(),
                22.
            )
            .is_empty()
        );
    }
    #[test]
    fn rail_picking_follows_the_curve_and_prefers_the_selected_overlap() {
        let a = Entity::from_bits(1);
        let b = Entity::from_bits(2);
        let mut network = Network::default();
        network.lines[0].stops = vec![a, b];
        network.lines[1].stops = vec![a, b];
        network.selected = 1;
        let from = Vec2::new(-140., -60.);
        let to = Vec2::new(140., 100.);
        let positions = |entity| {
            if entity == a {
                Some(from)
            } else if entity == b {
                Some(to)
            } else {
                None
            }
        };
        let path = crate::game::geometry::TrackPath::between(from, to);
        let midpoint = path.sample(path.length() * 0.5).0;
        assert_eq!(rail_segment_at(&network, midpoint, positions), Some((1, 0)));
        network.selected = 0;
        assert_eq!(rail_segment_at(&network, midpoint, positions), Some((0, 0)));
        assert!(rail_segment_at(&network, from, positions).is_none());
        assert!(rail_segment_at(&network, Vec2::new(0., 250.), positions).is_none());
        assert!(rail_segment_at(&network, Vec2::NAN, positions).is_none());
    }
    #[test]
    fn modal_screens_cancel_previews_while_planning_pause_preserves_them() {
        use bevy::state::app::StatesPlugin;
        let a = Entity::from_bits(1);
        let b = Entity::from_bits(2);
        let route = crate::game::network::Line {
            stops: vec![a, b],
            closed: false,
        };
        let mut app = App::new();
        app.add_plugins((crate::test_support::minimal_plugins(), StatesPlugin))
            .insert_state(GameState::Paused)
            .init_resource::<PointerState>()
            .add_systems(Update, cancel_inactive_draft);
        app.world_mut().resource_mut::<PointerState>().draft =
            Draft::begin_insert(0, &route, 0, crate::game::modes::GameMode::Normal);
        app.update();
        assert!(app.world().resource::<PointerState>().draft.is_some());
        let mut weekly = crate::game::progression::WeeklyProgress::seeded(0);
        weekly.offers = Some([
            crate::game::progression::Upgrade::Carriage,
            crate::game::progression::Upgrade::Tunnels,
        ]);
        app.insert_resource(weekly);
        app.update();
        assert!(app.world().resource::<PointerState>().draft.is_none());
        app.world_mut()
            .resource_mut::<crate::game::progression::WeeklyProgress>()
            .offers = None;
        app.world_mut().resource_mut::<PointerState>().draft =
            Draft::begin_insert(0, &route, 0, crate::game::modes::GameMode::Normal);
        app.insert_resource(crate::game::state::GameResult {
            station: Some(a),
            ..default()
        });
        app.update();
        assert!(app.world().resource::<PointerState>().draft.is_none());
    }
}

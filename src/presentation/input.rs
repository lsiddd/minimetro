//! Pointer projection and route editing controls.
use crate::{
    game::{
        network::{Draft, Network},
        state::GameState,
        stations::STATION_RADIUS,
        terrain::{RouteEnvironment, TunnelError},
    },
    presentation::{layout::palette_position, scene::MapCamera},
};
use bevy::prelude::*;
use bevy::window::PrimaryWindow;

/// Hit-test the rounded visible track; the selected colour wins overlapping ties.
pub fn rail_segment_at(
    network: &Network,
    position: Vec2,
    station_position: impl Fn(Entity) -> Option<Vec2>,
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
            if error > 11. || distance < 24. || path.length() - distance < 24. {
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

pub struct MapInputPlugin;
impl Plugin for MapInputPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<crate::presentation::view::MapView>()
            .init_resource::<PointerState>()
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
    let (view, environment, mut facility_requests, vehicles, mode, editor) = environment;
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
    let position = window
        .cursor_position()
        .and_then(|p| camera.viewport_to_world_2d(transform, p).ok());
    let hovered = position.and_then(|p| {
        environment
            .stations
            .iter()
            .filter_map(|(e, s)| {
                let d = s.position.distance(p);
                (d < STATION_RADIUS
                    * if environment.facilities.contains(e) {
                        1.5
                    } else {
                        1.0
                    }
                    + 10.0)
                    .then_some((e, d))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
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
        pointer.highlight_line = false;
        pointer.error = None;
        if let Some(position) = pointer.position {
            for index in 0..network.unlocked {
                if view
                    .to_ui(position)
                    .distance(palette_position(index, network.unlocked))
                    < 21.0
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
                crate::game::terminals::at(&network, point, |entity| {
                    environment
                        .stations
                        .get(entity)
                        .ok()
                        .map(|(_, station)| station.position)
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
                pointer.draft =
                    Draft::begin(network.selected, &network.lines[network.selected], station);
            } else if mode.active != crate::game::modes::GameMode::Extreme
                && let Some(position) = pointer.position
                && let Some((line, edge)) = rail_segment_at(&network, position, |entity| {
                    environment
                        .stations
                        .get(entity)
                        .ok()
                        .map(|(_, station)| station.position)
                })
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
    if mouse.pressed(MouseButton::Left) {
        let hovered = pointer.hovered;
        if let (Some(draft), Some(station)) = (&mut pointer.draft, hovered) {
            draft.visit_in_mode(station, &network, mode.active);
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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

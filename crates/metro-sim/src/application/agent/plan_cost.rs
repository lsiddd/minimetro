//! Route estimates from public geometry only; this module never receives a World.
use super::PublicObservation;
use crate::game::{
    commands::{ActionPlan, GameCommand, validate_line_edit},
    geometry::TrackPath,
    maps::CityMap,
    modes::GameMode,
    network::{Line, Network},
    terrain::{RouteEdits, Terrain, TunnelQuery, active_tunnel_count, valid_route_tunnel_count},
    tracks::{connects, path_for},
};
use bevy::prelude::*;
use serde::Serialize;
use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    sync::{LazyLock, Mutex, OnceLock, RwLock},
};

fn public_tunnel_query(city: CityMap) -> &'static TunnelQuery<'static> {
    static TERRAINS: LazyLock<[Terrain; CityMap::COUNT]> =
        LazyLock::new(|| CityMap::ALL.map(CityMap::terrain));
    static QUERIES: [OnceLock<TunnelQuery<'static>>; CityMap::COUNT] =
        [const { OnceLock::new() }; CityMap::COUNT];
    QUERIES[city.index()].get_or_init(|| TunnelQuery::indexed(&TERRAINS[city.index()]))
}

/// The public terrains above are immutable. Cache only their exact intersection
/// with a directed polyline. Nearby parallel lanes may share both end stations.
type PathCrossings = bevy::platform::collections::HashMap<Vec<[u32; 2]>, bool>;

#[derive(Default)]
struct PublicPathCrossings {
    paths: PathCrossings,
    scratch: Vec<[u32; 2]>,
}

impl PublicPathCrossings {
    fn crosses(&mut self, city: CityMap, path: &TrackPath) -> bool {
        static SHARED: LazyLock<RwLock<PathCrossings>> = LazyLock::new(RwLock::default);
        const MAX_PATHS: usize = 512;
        const MAX_POINTS_PER_PATH: usize = 256;
        if path.points().len() > MAX_POINTS_PER_PATH {
            return public_tunnel_query(city).needs_tunnel(path);
        }
        self.scratch.clear();
        self.scratch.push([city.index() as u32, 0]);
        self.scratch
            .extend(path.points().iter().map(|p| [p.x.to_bits(), p.y.to_bits()]));
        if let Some(&crosses) = self.paths.get(self.scratch.as_slice()) {
            return crosses;
        }
        let cached = SHARED
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(self.scratch.as_slice())
            .copied();
        let crosses = cached.unwrap_or_else(|| {
            let result = public_tunnel_query(city).needs_tunnel(path);
            let mut paths = SHARED.write().unwrap_or_else(|e| e.into_inner());
            if paths.len() >= 8192 {
                paths.clear();
            }
            paths.insert(self.scratch.clone(), result);
            result
        });
        if self.paths.len() == MAX_PATHS {
            self.paths.clear();
        }
        self.paths.insert(self.scratch.clone(), crosses);
        crosses
    }
}

fn path_crosses_water(city: CityMap, path: &TrackPath) -> bool {
    thread_local! { static PATHS: RefCell<PublicPathCrossings> = RefCell::default(); }
    PATHS.with_borrow_mut(|cache| cache.crosses(city, path))
}

type CrossingKey = (CityMap, [u32; 2], [u32; 2]);
thread_local! {
    // Successive catalogs often revisit an edge after the trains move. Cache only
    // the pure public geometry predicate. IDs, routes, stock and world ownership
    // can all change between requests. Each catalog worker owns a bounded table.
    static CROSSINGS: RefCell<HashMap<CrossingKey, bool>> = RefCell::default();
}

fn crosses_water(city: CityMap, start: Vec2, end: Vec2) -> bool {
    let bits = |v: Vec2| [v.x.to_bits(), v.y.to_bits()];
    let (start, end) = if bits(start) <= bits(end) {
        (start, end)
    } else {
        (end, start)
    };
    let key = (city, bits(start), bits(end));
    CROSSINGS.with_borrow_mut(|cache| {
        if let Some(&crosses) = cache.get(&key) {
            return crosses;
        }
        if cache.len() >= 4096 {
            cache.clear();
        }
        let crosses = public_tunnel_query(city).needs_tunnel(&TrackPath::between(start, end));
        cache.insert(key, crosses);
        crosses
    })
}

mod centerlines;
pub mod rail_graph;
use centerlines::Centerlines;

struct PublicNetwork {
    ids: HashMap<u64, Entity>,
    positions: HashMap<Entity, Vec2>,
    base: Network,
    complete: bool,
}

impl PublicNetwork {
    fn new(observation: &PublicObservation) -> Result<Self, String> {
        let mut ids = HashMap::new();
        let mut positions = HashMap::new();
        for (index, station) in observation.stations.iter().enumerate() {
            if !station.x.is_finite() || !station.y.is_finite() {
                return Err("public positions must be finite".into());
            }
            let entity = Entity::from_bits(index as u64 + 1);
            ids.insert(station.id, entity);
            positions.insert(entity, Vec2::new(station.x, station.y));
        }
        let mut base = Network::default();
        base.unlocked = observation.stock.unlocked_lines.min(7);
        let mut complete = true;
        for line in &observation.lines {
            if line.index >= base.lines.len() {
                return Err("public line index is out of range".into());
            }
            // Public line lists retain offscreen station IDs. Keep those vertices
            // for topology checks: deleting X from [A, X, B] invents an AB edge.
            // Handles without coordinates participate in structural validation,
            // while their incident edges have no public geometry estimate.
            let stops: Vec<_> = line
                .stops
                .iter()
                .map(|id| {
                    let next = ids.len() as u64 + 1;
                    *ids.entry(*id).or_insert_with(|| Entity::from_bits(next))
                })
                .collect();
            complete &= stops.iter().all(|stop| positions.contains_key(stop));
            base.lines[line.index] = Line {
                stops,
                closed: line.closed,
            };
        }
        Ok(Self {
            ids,
            positions,
            base,
            complete,
        })
    }

    fn route(&self, stops: &[u64], closed: bool) -> Option<Line> {
        Some(Line {
            stops: stops
                .iter()
                .map(|id| self.ids.get(id).copied())
                .collect::<Option<_>>()?,
            closed,
        })
    }
}

/// Project edit previews from the same public map, train-independent stock and
/// quantized station coordinates that a player can see. The ordinary geometry
/// validator includes parallel lanes and rounded bends. An occupied former
/// rail can still differ from this projection when a proposal reaches the game.
pub struct PublicRoutePreview {
    view: PublicNetwork,
    city: CityMap,
    free_tunnels: usize,
    displayed_budget: OnceLock<usize>,
    base_costs: OnceLock<[usize; 7]>,
    centerlines: Mutex<Centerlines>,
    occupied_crossings: Vec<(usize, Entity, Entity)>,
    mode: GameMode,
}

#[derive(PartialEq, Eq)]
pub struct RouteMaskKey {
    city: CityMap,
    mode: GameMode,
    unlocked: usize,
    tunnels: usize,
    lines: [Line; crate::game::network::MAX_LINES],
    stations: HashMap<u64, (Entity, Option<[u32; 2]>)>,
    occupied: Vec<(usize, Entity, Entity)>,
}

impl PublicRoutePreview {
    pub fn mask_key(&self) -> RouteMaskKey {
        let stations = self
            .view
            .ids
            .iter()
            .map(|(&id, &e)| {
                let point = self
                    .view
                    .positions
                    .get(&e)
                    .map(|p| [p.x.to_bits(), p.y.to_bits()]);
                (id, (e, point))
            })
            .collect();
        RouteMaskKey {
            city: self.city,
            mode: self.mode,
            unlocked: self.view.base.unlocked,
            tunnels: self.free_tunnels,
            lines: self.view.base.lines.clone(),
            stations,
            occupied: self.occupied_crossings.clone(),
        }
    }

    pub fn new(observation: &PublicObservation) -> Result<Self, String> {
        if observation.stations.len() > 4096 {
            return Err("public geometry request exceeds its budget".into());
        }
        let view = PublicNetwork::new(observation)?;
        Ok(Self {
            view,
            city: observation.map,
            free_tunnels: observation.stock.tunnels,
            displayed_budget: OnceLock::new(),
            base_costs: OnceLock::new(),
            centerlines: Mutex::default(),
            occupied_crossings: Vec::new(),
            mode: observation.mode,
        })
    }

    /// Include a crossing when a visible train is on the only displayed leg
    /// of its line. A removed crossing stays occupied until that train leaves.
    /// Public pixel quantization and old rails can still make an estimate differ.
    pub fn with_visible_occupied_tracks(observation: &PublicObservation) -> Result<Self, String> {
        let mut preview = Self::new(observation)?;
        if !preview.view.complete {
            return Ok(preview);
        }
        for (index, line) in preview.view.base.lines.iter().enumerate() {
            let [a, b] = line.stops.as_slice() else {
                continue;
            };
            let mut trains = observation
                .trains
                .iter()
                .filter(|t| t.line == index)
                .peekable();
            if trains.peek().is_none() {
                continue;
            }
            let Some(path) = path_for(&preview.view.base, index, *a, *b, |id| {
                preview.view.positions.get(&id).copied()
            }) else {
                continue;
            };
            // Both path endpoints and train positions have been rounded onto
            // the public pixel grid. A train well away may be on a former leg.
            if trains.any(|t| path.project(Vec2::new(t.x, t.y)).1 <= 3.)
                && path_crosses_water(preview.city, &path)
            {
                preview.occupied_crossings.push((index, *a, *b));
            }
        }
        Ok(preview)
    }

    fn retained_crossings(&self, network: &Network, index: usize, replacement: &Line) -> usize {
        self.occupied_crossings
            .iter()
            .filter(|&&(line, a, b)| {
                let route = if line == index {
                    replacement
                } else {
                    &network.lines[line]
                };
                !connects(route, a, b)
            })
            .count()
    }

    fn tunnels(&self, network: &Network) -> usize {
        active_tunnel_count(network, &self.view.positions, |path| {
            path_crosses_water(self.city, path)
        })
    }

    fn route_in(
        &self,
        network: &Network,
        index: usize,
        stops: &[u64],
        closed: bool,
        fast: bool,
    ) -> Option<Line> {
        let line = self.view.route(stops, closed)?;
        validate_line_edit(network, index, &line, self.mode).ok()?;
        if !self.view.complete {
            return Some(line);
        }
        if fast {
            let mut screen = self.centerlines.lock().unwrap_or_else(|e| e.into_inner());
            screen.bound_cache();
            let base_costs = self.base_costs.get_or_init(|| {
                self.view
                    .base
                    .lines
                    .each_ref()
                    .map(|line| screen.count(line, &self.view, self.city))
            });
            let mut total = screen.count(&line, &self.view, self.city);
            for (other, route) in network.lines.iter().enumerate() {
                if other != index {
                    total += if route == &self.view.base.lines[other] {
                        base_costs[other]
                    } else {
                        screen.count(route, &self.view, self.city)
                    };
                }
            }
            if total + self.retained_crossings(network, index, &line)
                > self.free_tunnels.saturating_add(base_costs.iter().sum())
                || screen.self_crossing(&line)
            {
                return None;
            }
        } else {
            let retained = self.retained_crossings(network, index, &line);
            let budget = || {
                *self.displayed_budget.get_or_init(|| {
                    self.free_tunnels
                        .saturating_add(self.tunnels(&self.view.base))
                })
            };
            // With at most three stops every pair of legs shares a station.
            // No geometry can fail if even a tunnel on every leg fits.
            if line.stops.len() <= 3 {
                let upper = retained
                    + line.connections().count()
                    + network
                        .lines
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| *i != index)
                        .map(|(_, other)| other.connections().count())
                        .sum::<usize>();
                if upper <= self.free_tunnels || upper <= budget() {
                    return Some(line);
                }
            }
            let mut proposed = network.clone();
            proposed.lines[index] = line.clone();
            let tunnels =
                valid_route_tunnel_count(&proposed, index, &self.view.positions, |path| {
                    path_crosses_water(self.city, path)
                })?;
            if tunnels + retained > budget() {
                return None;
            }
        }
        Some(line)
    }

    /// Reuse geometry across independent alternatives on a single public frame.
    pub fn line_validator(&self) -> impl FnMut(usize, &[u64], bool) -> bool + '_ {
        let network = &self.view.base;
        let mut batch = if self.view.complete && self.view.ids.len() <= 64 {
            RouteEdits::new(network, &self.view.positions, |path| {
                path_crosses_water(self.city, path)
            })
        } else {
            None
        };
        move |index, stops, closed| {
            let Some(batch) = &mut batch else {
                return self.allows_line(index, stops, closed);
            };
            let Some(line) = self.view.route(stops, closed) else {
                return false;
            };
            if validate_line_edit(network, index, &line, self.mode).is_err() {
                return false;
            }
            let retained = self.retained_crossings(network, index, &line);
            let budget = *self
                .displayed_budget
                .get_or_init(|| self.free_tunnels.saturating_add(self.tunnels(network)));
            batch
                .tunnel_count(index, &line)
                .is_some_and(|total| total + retained <= budget)
        }
    }

    /// A single edit. Unknown incident coordinates leave geometric feasibility open.
    pub fn allows_line(&self, line: usize, stops: &[u64], closed: bool) -> bool {
        self.route_in(&self.view.base, line, stops, closed, false)
            .is_some()
    }

    /// Inexpensive centerline estimate for large ranked action sets.
    /// Parallel lane offsets and occupied former tracks can change its result.
    pub fn fast_allows_line(&self, line: usize, stops: &[u64], closed: bool) -> bool {
        self.route_in(&self.view.base, line, stops, closed, true)
            .is_some()
    }

    /// Multi-command edits are checked in execution order. Fleet availability
    /// and hidden pending transfers remain the responsibility of the game.
    pub fn allows(&self, plan: &ActionPlan) -> bool {
        self.check_plan(plan, false)
    }

    pub fn fast_allows(&self, plan: &ActionPlan) -> bool {
        self.check_plan(plan, true)
    }

    fn check_plan(&self, plan: &ActionPlan, fast: bool) -> bool {
        if plan.actions.is_empty() || plan.actions.len() > 3 {
            return false;
        }
        let mut network = self.view.base.clone();
        for action in &plan.actions {
            if action.validate_mode(self.mode).is_err() {
                return false;
            }
            if let GameCommand::SetLine {
                line,
                stops,
                closed,
            } = action
            {
                let Some(replacement) = self.route_in(&network, *line, stops, *closed, fast) else {
                    return false;
                };
                network.lines[*line] = replacement;
            }
        }
        true
    }
}

#[derive(Debug, Serialize)]
pub struct PublicPlanCost {
    pub structural_valid: bool,
    pub estimated_tunnels: usize,
    pub tunnel_budget: usize,
    pub complete_geometry: bool,
    // Quantized station coordinates and unobserved occupied old rails prevent
    // claiming that this estimate is the exact live tunnel validation result.
    pub exact: bool,
    pub scope: &'static str,
}

pub fn public_plan_costs(
    observation: &PublicObservation,
    plans: &[ActionPlan],
) -> Result<Vec<PublicPlanCost>, String> {
    if plans.len() > 256 || observation.stations.len() > 4096 {
        return Err("public geometry request exceeds its budget".into());
    }
    let PublicNetwork {
        ids,
        positions,
        base,
        complete,
    } = PublicNetwork::new(observation)?;
    // Track centerlines omit occupied old rails and parallel lane offsets.
    let estimate = |line: &Line| {
        let mut counted = HashSet::new();
        line.connections()
            .filter(|(from, to)| {
                let (Some(start), Some(end)) = (positions.get(from), positions.get(to)) else {
                    return false;
                };
                let key = if from < to {
                    (*from, *to)
                } else {
                    (*to, *from)
                };
                counted.insert(key) && crosses_water(observation.map, *start, *end)
            })
            .count()
    };
    let base_costs = base.lines.each_ref().map(estimate);
    let initial_cost = base_costs.iter().sum::<usize>();
    let mut output = Vec::with_capacity(plans.len());
    for plan in plans {
        let mut network = base.clone();
        let mut valid = !plan.actions.is_empty() && plan.actions.len() <= 3;
        let mut line_costs = base_costs;
        let mut total = initial_cost;
        let mut peak = initial_cost;
        for action in &plan.actions {
            if action.validate_mode(observation.mode).is_err() {
                valid = false;
                break;
            }
            if let GameCommand::SetLine {
                line,
                stops,
                closed,
            } = action
            {
                let route = Line {
                    stops: stops.iter().filter_map(|id| ids.get(id).copied()).collect(),
                    closed: *closed,
                };
                if route.stops.len() != stops.len()
                    || validate_line_edit(&network, *line, &route, observation.mode).is_err()
                {
                    valid = false;
                    break;
                }
                let replacement = estimate(&route);
                total = total - line_costs[*line] + replacement;
                peak = peak.max(total);
                line_costs[*line] = replacement;
                network.lines[*line] = route;
            }
        }
        output.push(PublicPlanCost {
            structural_valid: valid,
            estimated_tunnels: peak,
            tunnel_budget: observation.stock.tunnels,
            complete_geometry: complete,
            exact: false,
            scope: "public_centerlines_without_lane_offsets_or_occupied_old_rails",
        });
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::application::agent::Simulator;

    fn public_fixture(routes: &[Vec<u64>]) -> PublicObservation {
        serde_json::from_value(serde_json::json!({
            "schema_version": 2, "rules_version": crate::game::RULES_VERSION,
            "tick": 0, "elapsed_seconds": 0.,
            "score": 0, "terminal": false, "upgrade_offers": [],
            "stations": [
                {"id": 1, "x": -200., "y": -300., "shape": "Circle",
                 "queue": [], "pressure": 0., "interchange": false},
                {"id": 2, "x": -200., "y": 300., "shape": "Triangle",
                 "queue": [], "pressure": 0., "interchange": false},
                {"id": 3, "x": 200., "y": -300., "shape": "Square",
                 "queue": [], "pressure": 0., "interchange": false}
            ],
            "lines": routes.iter().enumerate().map(|(index, stops)| {
                serde_json::json!({"index": index, "stops": stops, "closed": false})
            }).collect::<Vec<_>>(),
            "trains": [], "revision": 0, "map": "Procedural", "mode": "Normal",
            "stock": {"locomotives": 0, "carriages": 0, "tunnels": 0,
                      "interchanges": 0, "unlocked_lines": routes.len()}
        }))
        .unwrap()
    }

    fn route(line: usize, stops: &[u64]) -> GameCommand {
        GameCommand::SetLine {
            line,
            stops: stops.to_vec(),
            closed: false,
        }
    }

    #[test]
    fn exact_path_crossings_follow_the_bend_and_the_city_across_previews() {
        let start = Vec2::new(-200., -300.);
        let end = Vec2::new(200., -300.);
        let dry = TrackPath::from_points(vec![start, end]);
        let bent = TrackPath::from_points(vec![start, Vec2::new(-200., 300.), end]);
        assert!(!path_crosses_water(CityMap::Procedural, &dry));
        assert!(path_crosses_water(CityMap::Procedural, &bent));
        assert!(!path_crosses_water(CityMap::Procedural, &dry));
        // The procedural river reaches x = 2400. The Thames ends before it.
        let path = TrackPath::from_points(vec![Vec2::new(2400., 195.), Vec2::new(2402., 197.)]);
        assert!(path_crosses_water(CityMap::Procedural, &path));
        assert!(!path_crosses_water(CityMap::London, &path));
        assert!(path_crosses_water(CityMap::Procedural, &path));
    }

    #[test]
    fn action_preview_uses_rounded_track_and_available_tunnels() {
        let mut observation = public_fixture(&[vec![1, 2], vec![]]);
        // The first line already consumes the only crossing. Removing it can
        // free one tunnel in this projection before a second line uses it.
        let release = route(0, &[]);
        let crossing = route(1, &[1, 2]);
        let preview = PublicRoutePreview::new(&observation).unwrap();
        for check in [
            PublicRoutePreview::allows_line,
            PublicRoutePreview::fast_allows_line,
        ] {
            assert!(!check(&preview, 1, &[1, 2], false));
            assert!(check(&preview, 1, &[1, 3], false));
        }
        let release_first = ActionPlan {
            actions: vec![release.clone(), crossing.clone()],
        };
        let cross_first = ActionPlan {
            actions: vec![crossing, release],
        };
        for check in [PublicRoutePreview::allows, PublicRoutePreview::fast_allows] {
            assert!(check(&preview, &release_first));
            assert!(!check(&preview, &cross_first));
        }
        // A self-intersecting route fails even when tunnels are abundant.
        let mut fourth = observation.stations[0].clone();
        fourth.id = 4;
        fourth.x = 200.;
        fourth.y = 300.;
        observation.stations.push(fourth);
        observation.stock.tunnels = 20;
        let preview = PublicRoutePreview::new(&observation).unwrap();
        for check in [
            PublicRoutePreview::allows_line,
            PublicRoutePreview::fast_allows_line,
        ] {
            assert!(!check(&preview, 1, &[1, 4, 2, 3], false));
            assert!(check(&preview, 1, &[1, 3, 4, 2], false));
        }
    }

    #[test]
    fn short_route_budget_includes_the_closing_leg_and_other_lines() {
        let mut observation = public_fixture(&[vec![1, 2], vec![]]);
        observation.stock.tunnels = 1;
        let preview = PublicRoutePreview::new(&observation).unwrap();
        assert!(preview.allows_line(1, &[1, 3, 2], false));
        assert!(!preview.allows_line(1, &[1, 3, 2], true));
        observation.stock.tunnels = 3;
        let preview = PublicRoutePreview::new(&observation).unwrap();
        assert!(preview.allows_line(1, &[1, 3, 2], true));
        assert!(!preview.allows_line(1, &[1, 3, 1], true));
    }

    #[test]
    fn action_preview_preserves_offscreen_legs_but_checks_known_topology() {
        let observation = public_fixture(&[vec![1, 99], vec![]]);
        let preview = PublicRoutePreview::new(&observation).unwrap();
        for check in [
            PublicRoutePreview::allows_line,
            PublicRoutePreview::fast_allows_line,
        ] {
            assert!(check(&preview, 0, &[3, 1, 99], false));
            assert!(!check(&preview, 0, &[1, 99, 1], false));
            assert!(!check(&preview, 0, &[3, 88], false));
        }
    }

    #[test]
    fn a_train_on_a_two_stop_crossing_keeps_its_tunnel_through_edits() {
        let mut observation = public_fixture(&[vec![1, 2]]);
        observation.trains.push(
            serde_json::from_value(serde_json::json!({
                "id": 20, "line": 0, "x": -200., "y": 0., "angle": 0.,
                "carriages": 0, "passengers": [[]]
            }))
            .unwrap(),
        );
        let edit = ActionPlan {
            actions: vec![route(0, &[]), route(0, &[2, 3])],
        };
        assert!(PublicRoutePreview::new(&observation).unwrap().allows(&edit));
        let preview = PublicRoutePreview::with_visible_occupied_tracks(&observation).unwrap();
        for check in [PublicRoutePreview::allows, PublicRoutePreview::fast_allows] {
            assert!(!check(&preview, &edit));
        }
        assert!(preview.allows_line(0, &[2, 1], false));
        observation.stock.tunnels = 1;
        assert!(
            PublicRoutePreview::with_visible_occupied_tracks(&observation)
                .unwrap()
                .allows(&edit)
        );
        observation.stock.tunnels = 0;
        assert!(
            !PublicRoutePreview::with_visible_occupied_tracks(&observation)
                .unwrap()
                .allows(&edit)
        );
        observation.trains[0].x = 350.;
        assert!(
            PublicRoutePreview::with_visible_occupied_tracks(&observation)
                .unwrap()
                .allows(&edit)
        );
    }

    #[test]
    fn missing_coordinates_do_not_create_shared_connections_or_crossing_estimates() {
        let observation = public_fixture(&[
            vec![1, 99, 2],
            vec![1, 99, 2],
            vec![1, 99, 2],
            vec![1, 99, 2],
            vec![],
        ]);
        let before = observation.clone();
        let costs = public_plan_costs(
            &observation,
            &[
                ActionPlan {
                    actions: vec![GameCommand::Wait],
                },
                ActionPlan {
                    actions: vec![route(4, &[1, 2])],
                },
            ],
        )
        .unwrap();
        // X=99 is publicly named but offscreen. Neither AX nor XB has known
        // geometry; four such routes must not become four invented AB edges.
        assert!(costs.iter().all(|cost| cost.structural_valid));
        assert!(
            costs
                .iter()
                .all(|cost| !cost.complete_geometry && !cost.exact)
        );
        assert_eq!(costs[0].estimated_tunnels, 0);
        assert_eq!(costs[1].estimated_tunnels, 1);
        assert_eq!(observation, before);
    }

    #[test]
    fn incomplete_route_still_estimates_each_connection_with_known_endpoints() {
        let observation = public_fixture(&[vec![1, 2, 99]]);
        let costs = public_plan_costs(
            &observation,
            &[ActionPlan {
                actions: vec![GameCommand::Wait],
            }],
        )
        .unwrap();
        assert!(costs[0].structural_valid);
        assert!(!costs[0].complete_geometry);
        // AB remains known; BX is unknown, rather than a reason to discard AB.
        assert_eq!(costs[0].estimated_tunnels, 1);
    }

    #[test]
    fn real_four_line_sharing_still_rejects_a_fifth_despite_incomplete_geometry() {
        let observation = public_fixture(&[
            vec![1, 2],
            vec![1, 2],
            vec![1, 2],
            vec![1, 2],
            vec![1, 99, 2],
        ]);
        let costs = public_plan_costs(
            &observation,
            &[ActionPlan {
                actions: vec![route(4, &[1, 2])],
            }],
        )
        .unwrap();
        assert!(!costs[0].structural_valid);
        assert!(!costs[0].complete_geometry);
    }

    #[test]
    fn incomplete_geometry_topology_checks_follow_command_order() {
        let observation = public_fixture(&[
            vec![1, 2],
            vec![1, 2],
            vec![1, 2],
            vec![1, 2],
            vec![1, 99, 2],
        ]);
        let costs = public_plan_costs(
            &observation,
            &[
                ActionPlan {
                    actions: vec![route(0, &[]), route(4, &[1, 2])],
                },
                ActionPlan {
                    actions: vec![route(4, &[1, 2]), route(0, &[])],
                },
            ],
        )
        .unwrap();
        assert!(costs[0].structural_valid);
        assert!(!costs[1].structural_valid);
    }

    #[test]
    fn extreme_mode_preserves_offscreen_ids_in_previous_route() {
        let mut observation = public_fixture(&[vec![1, 99, 2]]);
        observation.mode = crate::game::modes::GameMode::Extreme;
        let costs = public_plan_costs(
            &observation,
            &[
                ActionPlan {
                    actions: vec![route(0, &[1, 2])],
                },
                ActionPlan {
                    actions: vec![route(0, &[1, 99, 2, 3])],
                },
            ],
        )
        .unwrap();
        assert!(!costs[0].structural_valid);
        assert!(costs[1].structural_valid);
        assert!(costs.iter().all(|cost| !cost.complete_geometry));
    }

    #[test]
    fn public_crossing_cache_tracks_coordinates_and_city_across_catalogs() {
        let mut observation = public_fixture(&[vec![1, 2]]);
        let wait = ActionPlan {
            actions: vec![GameCommand::Wait],
        };
        // Same IDs in different worlds, then the same world after camera quantization changes.
        for city in CityMap::ALL {
            observation.map = city;
            let terrain = city.terrain();
            for (start, end) in [
                (Vec2::new(-200., -300.), Vec2::new(-200., 300.)),
                (Vec2::new(-200., -300.), Vec2::new(200., -300.)),
                (Vec2::new(200., -300.), Vec2::new(-200., -300.)),
            ] {
                observation.stations[0].x = start.x;
                observation.stations[0].y = start.y;
                observation.stations[1].x = end.x;
                observation.stations[1].y = end.y;
                let costs = public_plan_costs(&observation, std::slice::from_ref(&wait)).unwrap();
                assert_eq!(
                    costs[0].estimated_tunnels,
                    usize::from(terrain.needs_tunnel(&TrackPath::between(start, end))),
                    "{city:?} {start:?} {end:?}"
                );
            }
        }
    }

    #[test]
    fn compound_plans_track_peak_cost_across_edits_to_the_same_or_different_lines() {
        let observation = public_fixture(&[vec![1, 2], vec![]]);
        let plans = [
            ActionPlan {
                actions: vec![route(0, &[]), route(1, &[1, 2])],
            },
            ActionPlan {
                actions: vec![route(1, &[1, 2]), route(0, &[])],
            },
            ActionPlan {
                actions: vec![route(0, &[]), route(0, &[1, 2])],
            },
        ];
        let costs = public_plan_costs(&observation, &plans).unwrap();
        assert!(costs.iter().all(|cost| cost.structural_valid));
        assert_eq!(
            costs
                .iter()
                .map(|c| c.estimated_tunnels)
                .collect::<Vec<_>>(),
            [1, 2, 1]
        );
    }

    #[test]
    fn complete_geometry_keeps_peak_costs_and_uncertain_resource_estimates_unmasked() {
        let observation = public_fixture(&[vec![1, 2]]);
        let costs = public_plan_costs(
            &observation,
            &[
                ActionPlan {
                    actions: vec![GameCommand::Wait],
                },
                ActionPlan {
                    actions: vec![route(0, &[1, 2, 3])],
                },
                ActionPlan {
                    actions: vec![route(0, &[])],
                },
            ],
        )
        .unwrap();
        assert_eq!(
            costs
                .iter()
                .map(|cost| cost.estimated_tunnels)
                .collect::<Vec<_>>(),
            vec![1, 2, 1]
        );
        assert!(
            costs
                .iter()
                .all(|cost| cost.structural_valid && cost.complete_geometry)
        );
        assert!(
            costs
                .iter()
                .all(|cost| !cost.exact && cost.tunnel_budget == 0)
        );
    }

    #[test]
    fn costs_depend_only_on_public_geometry_and_reject_two_stop_rings() {
        let mut simulator = Simulator::new(42);
        let observation = simulator.observe();
        let stops = observation
            .stations
            .iter()
            .take(2)
            .map(|s| s.id)
            .collect::<Vec<_>>();
        let plans = [
            ActionPlan {
                actions: vec![GameCommand::SetLine {
                    line: 0,
                    stops: stops.clone(),
                    closed: false,
                }],
            },
            ActionPlan {
                actions: vec![GameCommand::SetLine {
                    line: 0,
                    stops,
                    closed: true,
                }],
            },
        ];
        let costs = public_plan_costs(&observation, &plans).unwrap();
        assert!(costs[0].structural_valid);
        assert!(!costs[1].structural_valid);
        assert!(!costs[0].exact);
        assert_eq!(costs[0].tunnel_budget, observation.stock.tunnels);
    }
}

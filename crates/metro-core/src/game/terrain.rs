//! River geometry and tunnel allocation use the exact same rendered track paths.
mod allocation_cache;
mod intersections;
mod path_cache;
pub use crate::game::corridors::edits::RouteEdits;
use crate::game::{
    geometry::TrackPath,
    modes::GameMode,
    network::{Line, Network},
    simulation::{RailLeg, Train},
    stations::Station,
    tracks::{TrackLayout, valid_line_geometry},
};
pub use allocation_cache::TunnelAllocationCache;
use bevy::{ecs::system::SystemParam, prelude::*};
pub use intersections::TunnelQuery;
pub use path_cache::public_tunnel_query;
use std::{borrow::Cow, collections::HashMap};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct River {
    #[serde(with = "crate::game::serialization::vec2s")]
    pub centers: Vec<Vec2>,
    #[serde(with = "crate::game::serialization::ribbon")]
    pub ribbon: Vec<[Vec2; 2]>,
    pub half_width: f32,
    pub widths: Vec<f32>,
    pub islands: Vec<crate::game::islands::Island>,
}
impl Default for River {
    fn default() -> Self {
        let centers = (-250..=250)
            .map(|i| {
                let x = i as f32 * 24.0;
                Vec2::new(x, -30.0 + (x / 150.0).sin() * 55.0 + x * 0.10)
            })
            .collect();
        Self {
            centers,
            ribbon: Vec::new(),
            half_width: 15.0,
            widths: Vec::new(),
            islands: Vec::new(),
        }
    }
}
impl River {
    /// Sample the centerline at X. A ribbon can cross the same X more than once.
    /// Use `contains`, `banks` or `section` for complete ribbon geometry.
    pub fn center_y(&self, x: f32) -> f32 {
        if !self.ribbon.is_empty() {
            return self
                .centers
                .windows(2)
                .find_map(|pair| {
                    let delta = pair[1] - pair[0];
                    (delta.x.abs() > 0.00001
                        && x >= pair[0].x.min(pair[1].x)
                        && x <= pair[0].x.max(pair[1].x))
                    .then(|| pair[0].y + delta.y * (x - pair[0].x) / delta.x)
                })
                .unwrap_or_else(|| self.centers.first().map_or(0., |point| point.y));
        }
        let i = self
            .centers
            .partition_point(|p| p.x < x)
            .clamp(1, self.centers.len() - 1);
        let a = self.centers[i - 1];
        let b = self.centers[i];
        a.y + (b.y - a.y) * ((x - a.x) / (b.x - a.x)).clamp(0.0, 1.0)
    }
    /// Interpolated half-width for rivers defined by a centerline.
    pub fn width_at(&self, x: f32) -> f32 {
        if self.widths.len() != self.centers.len() {
            return self.half_width;
        }
        let i = self
            .centers
            .partition_point(|point| point.x < x)
            .clamp(1, self.centers.len() - 1);
        let t = ((x - self.centers[i - 1].x) / (self.centers[i].x - self.centers[i - 1].x))
            .clamp(0., 1.);
        self.widths[i - 1] + (self.widths[i] - self.widths[i - 1]) * t
    }
    pub fn section(&self, index: usize) -> [Vec2; 2] {
        self.ribbon.get(index).copied().unwrap_or_else(|| {
            let point = self.centers[index];
            let offset = Vec2::Y * self.width_at(point.x);
            [point - offset, point + offset]
        })
    }
    pub fn banks(&self) -> impl Iterator<Item = (Vec2, Vec2)> + '_ {
        let widths = if self.widths.len() == self.centers.len() {
            self.widths.as_slice()
        } else {
            &[]
        };
        let profile = self
            .ribbon
            .is_empty()
            .then_some(self.centers.as_slice())
            .into_iter()
            .flat_map(move |centers| {
                centers
                    .windows(2)
                    .enumerate()
                    .flat_map(move |(index, pair)| {
                        [-1., 1.].into_iter().map(move |side| {
                            (
                                pair[0]
                                    + Vec2::Y
                                        * widths.get(index).copied().unwrap_or(self.half_width)
                                        * side,
                                pair[1]
                                    + Vec2::Y
                                        * widths.get(index + 1).copied().unwrap_or(self.half_width)
                                        * side,
                            )
                        })
                    })
            });
        let ribbon = self
            .ribbon
            .windows(2)
            .flat_map(|pair| [(pair[0][0], pair[1][0]), (pair[0][1], pair[1][1])]);
        let endcaps = self
            .ribbon
            .first()
            .into_iter()
            .chain(self.ribbon.last())
            .map(|pair| (pair[0], pair[1]));
        profile.chain(ribbon).chain(endcaps).chain(
            self.islands
                .iter()
                .flat_map(crate::game::islands::Island::banks),
        )
    }
    pub fn contains(&self, p: Vec2) -> bool {
        (if self.ribbon.is_empty() {
            (p.y - self.center_y(p.x)).abs() <= self.width_at(p.x)
        } else {
            crate::game::river_ribbon::contains(&self.ribbon, p)
        }) && !self.islands.iter().any(|island| island.contains(p))
    }
    pub fn is_land(&self, p: Vec2, clearance: f32) -> bool {
        !self.contains(p)
            && self
                .banks()
                .all(|(a, b)| crate::game::islands::bank_distance(p, a, b) >= clearance)
    }
    /// Distances where the track actually changes between water and land.
    pub fn shore_crossings(&self, path: &TrackPath) -> Vec<f32> {
        let mut cuts = vec![0., path.length()];
        let mut offset = 0.;
        for track in path.points().windows(2) {
            let direction = track[1] - track[0];
            let length = direction.length();
            for (a, b) in self.banks() {
                let bank = b - a;
                let denominator = direction.perp_dot(bank);
                if denominator.abs() < 0.00001 {
                    continue;
                }
                let t = (a - track[0]).perp_dot(bank) / denominator;
                let u = (a - track[0]).perp_dot(direction) / denominator;
                if (0. ..=1.).contains(&t) && (0. ..=1.).contains(&u) {
                    cuts.push(offset + t * length);
                }
            }
            offset += length;
        }
        cuts.sort_by(f32::total_cmp);
        cuts.dedup_by(|a, b| (*a - *b).abs() < 0.0001);
        cuts.windows(3)
            .filter_map(|triple| {
                let before = self.contains(path.sample((triple[0] + triple[1]) * 0.5).0);
                let after = self.contains(path.sample((triple[1] + triple[2]) * 0.5).0);
                (before != after).then_some(triple[1])
            })
            .collect()
    }
    pub fn intersects(&self, path: &TrackPath) -> bool {
        path.points().iter().any(|point| self.contains(*point))
            || path.points().windows(2).any(|track| {
                self.banks()
                    .any(|(a, b)| segments_intersect(track[0], track[1], a, b))
            })
    }
}
fn segments_intersect(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> bool {
    let ab = b - a;
    let cd = d - c;
    let denominator = ab.perp_dot(cd);
    if denominator.abs() < 0.00001 {
        return false;
    }
    let t = (c - a).perp_dot(cd) / denominator;
    let u = (c - a).perp_dot(ab) / denominator;
    (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u)
}
#[derive(Resource, Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct Terrain {
    pub river: Option<River>,
}
impl Terrain {
    pub(crate) fn same_geometry(&self, other: &Self) -> bool {
        allocation_cache::same_terrain(self, other)
    }

    pub fn river_map() -> Self {
        Self {
            river: Some(River::default()),
        }
    }
    pub fn is_land(&self, p: Vec2, clearance: f32) -> bool {
        self.river.as_ref().is_none_or(|r| r.is_land(p, clearance))
    }
    pub fn needs_tunnel(&self, path: &TrackPath) -> bool {
        self.river.as_ref().is_some_and(|r| r.intersects(path))
    }
    pub fn cached_needs_tunnel(&self, path: &TrackPath) -> bool {
        path_cache::with_crossings(self, |crosses| crosses(path))
    }
}
#[derive(Resource, Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TunnelBudget {
    pub total: usize,
}
impl TunnelBudget {
    pub(crate) fn validate(
        &self,
        network: &Network,
        index: usize,
        line: &Line,
        terrain: &Terrain,
        positions: &HashMap<Entity, Vec2>,
        occupied: &[(usize, Entity, Entity, TrackPath)],
    ) -> Result<(), TunnelError> {
        if network
            .validate_line_edit(index, line, GameMode::Normal)
            .is_err()
            || !crate::game::tracks::valid_route_geometry(network, index, line, positions)
        {
            return Err(TunnelError::InvalidRoute);
        }
        let required =
            allocations(terrain, network, Some((index, line)), positions, occupied).len();
        if required > self.total {
            Err(TunnelError::Insufficient {
                required,
                total: self.total,
            })
        } else {
            Ok(())
        }
    }
}

impl Default for TunnelBudget {
    fn default() -> Self {
        Self { total: 3 }
    }
}
#[derive(Resource, Debug, Default, PartialEq, Eq)]
pub struct TunnelUsage {
    pub used: usize,
    pub available: usize,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TunnelError {
    InvalidRoute,
    Insufficient { required: usize, total: usize },
}
impl std::fmt::Display for TunnelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidRoute => f.write_str("Invalid route geometry"),
            Self::Insufficient { required, total } => {
                write!(f, "Route needs {required} tunnels; {total} available")
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TunnelKey {
    pub line: usize,
    pub a: Entity,
    pub b: Entity,
}
impl TunnelKey {
    pub fn new(line: usize, a: Entity, b: Entity) -> Self {
        if a.to_bits() < b.to_bits() {
            Self { line, a, b }
        } else {
            Self { line, a: b, b: a }
        }
    }
}
/// One tunnel per uninterrupted station-to-station crossing, including occupied old rails.
pub fn allocations(
    terrain: &Terrain,
    network: &Network,
    replacement: Option<(usize, &Line)>,
    positions: &HashMap<Entity, Vec2>,
    occupied: &[(usize, Entity, Entity, TrackPath)],
) -> HashMap<TunnelKey, TrackPath> {
    let mut result = HashMap::new();
    for (key, path) in crossing_paths(terrain, network, replacement, positions, occupied) {
        result.entry(key).or_insert(path);
    }
    result
}
fn visit_active_tracks(
    network: &Network,
    layout: &TrackLayout<impl Fn(Entity) -> Option<Vec2>>,
    mut visit: impl FnMut(usize, Entity, Entity, Cow<'_, TrackPath>),
) {
    for (index, line) in network.lines.iter().enumerate() {
        for (from, to) in line.connections() {
            if let Some(path) = layout.curve(index, from, to) {
                visit(index, from, to, path);
            }
        }
    }
}

/// Count allocations on the displayed rails, without occupied former rails.
/// Public edit previews can reuse the pure water predicate for identical paths.
pub fn active_tunnel_count(
    network: &Network,
    positions: &HashMap<Entity, Vec2>,
    needs_tunnel: impl FnMut(&TrackPath) -> bool,
) -> usize {
    let layout = TrackLayout::new(network, |id| positions.get(&id).copied());
    count_tunnels(network, &layout, needs_tunnel)
}

pub fn valid_route_tunnel_count(
    proposed: &Network,
    index: usize,
    positions: &HashMap<Entity, Vec2>,
    needs_tunnel: impl FnMut(&TrackPath) -> bool,
) -> Option<usize> {
    let line = proposed.lines.get(index)?;
    let layout = crate::game::corridors::preview_layout(proposed, positions);
    valid_line_geometry(&layout, index, line)
        .then(|| count_tunnels(proposed, &layout, needs_tunnel))
}

fn count_tunnels(
    network: &Network,
    layout: &TrackLayout<impl Fn(Entity) -> Option<Vec2>>,
    mut needs_tunnel: impl FnMut(&TrackPath) -> bool,
) -> usize {
    let mut keys = std::collections::HashSet::new();
    visit_active_tracks(network, layout, |index, from, to, path| {
        let key = TunnelKey::new(index, from, to);
        if !keys.contains(&key) && needs_tunnel(&path) {
            keys.insert(key);
        }
    });
    keys.len()
}

/// Physical crossings include both a new lane and any old occupied path.
pub fn crossing_paths(
    terrain: &Terrain,
    network: &Network,
    replacement: Option<(usize, &Line)>,
    positions: &HashMap<Entity, Vec2>,
    occupied: &[(usize, Entity, Entity, TrackPath)],
) -> Vec<(TunnelKey, TrackPath)> {
    let mut effective = network.clone();
    if let Some((index, line)) = replacement {
        effective.lines[index] = line.clone();
    }
    let mut result = Vec::new();
    let mut seen = std::collections::HashSet::new();
    path_cache::with_crossings(terrain, |crosses| {
        let mut add = |line, from: Entity, to: Entity, path: Cow<'_, TrackPath>| {
            if !crosses(&path) {
                return;
            }
            let mut geometry = path
                .points()
                .iter()
                .map(|point| (point.x.to_bits(), point.y.to_bits()))
                .collect::<Vec<_>>();
            if from.to_bits() > to.to_bits() {
                geometry.reverse();
            }
            let key = TunnelKey::new(line, from, to);
            if seen.insert((key, geometry)) {
                result.push((key, path.into_owned()));
            }
        };
        let layout = TrackLayout::new(&effective, |id| positions.get(&id).copied());
        visit_active_tracks(&effective, &layout, &mut add);
        for (line, from, to, path) in occupied {
            add(*line, *from, *to, Cow::Borrowed(path));
        }
    });
    result
}

#[derive(SystemParam)]
pub struct RouteEnvironment<'w, 's> {
    pub stations: Query<'w, 's, (Entity, &'static Station)>,
    pub legs: Query<'w, 's, (&'static Train, Ref<'static, RailLeg>)>,
    pub terrain: Res<'w, Terrain>,
    pub budget: Res<'w, TunnelBudget>,
    pub facilities: Query<'w, 's, (), With<crate::game::interchanges::Interchange>>,
}
impl RouteEnvironment<'_, '_> {
    fn positions(&self) -> HashMap<Entity, Vec2> {
        self.stations
            .iter()
            .map(|(entity, station)| (entity, station.position))
            .collect()
    }
    fn occupied(&self) -> Vec<(usize, Entity, Entity, TrackPath)> {
        self.legs
            .iter()
            .map(|(train, leg)| (train.line, leg.from, leg.to, leg.path.clone()))
            .collect()
    }
    pub fn allocated(
        &self,
        network: &Network,
        replacement: Option<(usize, &Line)>,
    ) -> HashMap<TunnelKey, TrackPath> {
        allocations(
            &self.terrain,
            network,
            replacement,
            &self.positions(),
            &self.occupied(),
        )
    }
    pub fn crossings(&self, network: &Network) -> Vec<(TunnelKey, TrackPath)> {
        crossing_paths(
            &self.terrain,
            network,
            None,
            &self.positions(),
            &self.occupied(),
        )
    }
    pub fn validate(
        &self,
        network: &Network,
        index: usize,
        line: &Line,
    ) -> Result<(), TunnelError> {
        self.budget.validate(
            network,
            index,
            line,
            &self.terrain,
            &self.positions(),
            &self.occupied(),
        )
    }
}
pub struct TerrainPlugin;
impl Plugin for TerrainPlugin {
    fn build(&self, app: &mut App) {
        // A dry map remains useful for isolated simulation fixtures.
        if !app.world().contains_resource::<Terrain>() {
            app.insert_resource(Terrain::river_map());
        }
        app.init_resource::<TunnelBudget>()
            .init_resource::<TunnelUsage>()
            .add_systems(PostUpdate, update_usage);
    }
}
pub(crate) fn update_usage(
    environment: RouteEnvironment,
    mut cache: Local<TunnelAllocationCache>,
    network: Res<Network>,
    mut usage: ResMut<TunnelUsage>,
    mut removed: RemovedComponents<RailLeg>,
    changed_stations: Query<(), Changed<Station>>,
    mut removed_stations: RemovedComponents<Station>,
) {
    let removed = removed.read().count() > 0;
    let stations_removed = removed_stations.read().count() > 0;
    if !usage.is_added()
        && !removed
        && !stations_removed
        && changed_stations.is_empty()
        && !network.is_changed()
        && !environment.terrain.is_changed()
        && !environment.budget.is_changed()
        && !environment.legs.iter().any(|(_, leg)| leg.is_changed())
    {
        return;
    }
    let used = cache.used(
        &environment.terrain,
        &network,
        &environment.positions(),
        &environment.occupied(),
    );
    let updated = TunnelUsage {
        used,
        available: environment.budget.total.saturating_sub(used),
    };
    if *usage != updated {
        *usage = updated;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn flat() -> Terrain {
        Terrain {
            river: Some(River {
                centers: vec![Vec2::new(-1000.0, 0.0), Vec2::new(1000.0, 0.0)],
                half_width: 15.0,
                ..default()
            }),
        }
    }
    #[test]
    fn stock_recomputes_when_station_geometry_changes_without_a_route_edit() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(flat())
            .init_resource::<Network>()
            .insert_resource(TunnelBudget { total: 3 })
            .add_plugins(TerrainPlugin);
        let [a, b] = [Vec2::new(-80., -80.), Vec2::new(80., 80.)].map(|position| {
            app.world_mut()
                .spawn(Station {
                    shape: crate::game::stations::Shape::Circle,
                    position,
                })
                .id()
        });
        app.world_mut().resource_mut::<Network>().lines[0].stops = vec![a, b];
        app.update();
        app.update();
        assert_eq!(app.world().resource::<TunnelUsage>().available, 2);
        app.world_mut().get_mut::<Station>(b).unwrap().position.y = -80.;
        app.update();
        assert_eq!(app.world().resource::<TunnelUsage>().available, 3);
    }
    #[test]
    fn collision_uses_entire_curve_including_same_bank_water_excursions() {
        let terrain = flat();
        assert!(terrain.needs_tunnel(&TrackPath::between(
            Vec2::new(-50.0, -80.0),
            Vec2::new(60.0, 80.0)
        )));
        assert!(!terrain.needs_tunnel(&TrackPath::between(
            Vec2::new(-50.0, 80.0),
            Vec2::new(60.0, 80.0)
        )));
        let bowed = Terrain {
            river: Some(River {
                centers: vec![
                    Vec2::new(-1000.0, 0.0),
                    Vec2::new(0.0, 100.0),
                    Vec2::new(1000.0, 0.0),
                ],
                half_width: 15.0,
                ..default()
            }),
        };
        assert!(bowed.needs_tunnel(&TrackPath::between(
            Vec2::new(-900.0, 60.0),
            Vec2::new(900.0, 60.0)
        )));
        assert!(!terrain.is_land(Vec2::new(0.0, 20.0), 14.0));
        assert!(terrain.is_land(Vec2::new(0.0, 40.0), 14.0));
    }
    #[test]
    fn each_line_and_loop_crossing_is_counted_but_reverse_duplicate_legs_are_shared() {
        let a = Entity::from_bits(1);
        let b = Entity::from_bits(2);
        let c = Entity::from_bits(3);
        let positions = HashMap::from([
            (a, Vec2::new(-80.0, -80.0)),
            (b, Vec2::new(0.0, 80.0)),
            (c, Vec2::new(80.0, -80.0)),
        ]);
        let mut network = Network::default();
        network.lines[0] = Line {
            stops: vec![a, b, c],
            closed: true,
        };
        let occupied = vec![(0, b, a, TrackPath::between(positions[&b], positions[&a]))];
        assert_eq!(
            allocations(&flat(), &network, None, &positions, &occupied).len(),
            2
        );
        network.lines[1].stops = vec![a, b];
        assert_eq!(
            allocations(&flat(), &network, None, &positions, &occupied).len(),
            3
        );
    }
    #[test]
    fn removing_crossing_retains_reservation_until_train_releases_the_old_leg() {
        let a = Entity::from_bits(1);
        let b = Entity::from_bits(2);
        let positions = HashMap::from([(a, Vec2::new(0.0, -80.0)), (b, Vec2::new(0.0, 80.0))]);
        let network = Network::default();
        let occupied = vec![(0, a, b, TrackPath::between(positions[&a], positions[&b]))];
        assert_eq!(
            allocations(&flat(), &network, None, &positions, &occupied).len(),
            1
        );
        assert!(allocations(&flat(), &network, None, &positions, &[]).is_empty());
    }
    #[test]
    fn dry_maps_never_consume_tunnels() {
        assert!(
            !Terrain::default()
                .needs_tunnel(&TrackPath::between(Vec2::splat(-500.0), Vec2::splat(500.0)))
        );
    }
    #[test]
    fn validation_rejects_over_budget_edits_until_the_occupied_crossing_is_released() {
        use bevy::ecs::system::RunSystemOnce;
        let mut app = App::new();
        app.insert_resource(flat())
            .insert_resource(TunnelBudget { total: 1 })
            .init_resource::<Network>();
        let ids = [
            Vec2::new(-80.0, -80.0),
            Vec2::new(0.0, 80.0),
            Vec2::new(80.0, -80.0),
        ]
        .map(|position| {
            app.world_mut()
                .spawn(Station {
                    shape: crate::game::stations::Shape::Circle,
                    position,
                })
                .id()
        });
        let route = Line {
            stops: vec![ids[0], ids[1]],
            closed: false,
        };
        app.world_mut().resource_mut::<Network>().lines[0] = route.clone();
        let test = move |environment: RouteEnvironment, network: Res<Network>| {
            environment.validate(&network, 1, &route)
        };
        assert_eq!(
            app.world_mut().run_system_once(test).unwrap(),
            Err(TunnelError::Insufficient {
                required: 2,
                total: 1
            })
        );
        let train = app
            .world_mut()
            .spawn((
                Train {
                    track_revision: 0,
                    line: 0,
                    distance: 20.0,
                    direction: 1,
                    dwell: 0.0,
                },
                RailLeg {
                    from: ids[0],
                    to: ids[1],
                    path: TrackPath::between(Vec2::new(-80.0, -80.0), Vec2::new(0.0, 80.0)),
                },
            ))
            .id();
        app.world_mut().resource_mut::<Network>().lines[0] = default();
        let route = Line {
            stops: vec![ids[1], ids[2]],
            closed: false,
        };
        let check = route.clone();
        assert!(
            app.world_mut()
                .run_system_once(
                    move |e: RouteEnvironment, n: Res<Network>| e.validate(&n, 1, &check)
                )
                .unwrap()
                .is_err()
        );
        app.world_mut().despawn(train);
        assert!(
            app.world_mut()
                .run_system_once(
                    move |e: RouteEnvironment, n: Res<Network>| e.validate(&n, 1, &route)
                )
                .unwrap()
                .is_ok()
        );
    }
    #[test]
    fn widening_a_shared_bundle_revalidates_crossings_on_the_other_colours() {
        let a = Entity::from_bits(1);
        let b = Entity::from_bits(2);
        let positions = HashMap::from([(a, Vec2::new(-150., 100.)), (b, Vec2::new(150., 100.))]);
        let terrain = Terrain {
            river: Some(River {
                centers: vec![
                    Vec2::new(-500., 0.),
                    Vec2::new(-150., 0.),
                    Vec2::new(0., 70.),
                    Vec2::new(150., 0.),
                    Vec2::new(500., 0.),
                ],
                half_width: 15.,
                ..default()
            }),
        };
        let mut network = Network {
            unlocked: 4,
            ..default()
        };
        for route in &mut network.lines[..3] {
            route.stops = vec![a, b];
        }
        assert!(allocations(&terrain, &network, None, &positions, &[]).is_empty());
        let extra = Line {
            stops: vec![a, b],
            closed: false,
        };
        let crossings = allocations(&terrain, &network, Some((3, &extra)), &positions, &[]);
        assert_eq!(crossings.len(), 1);
        assert_eq!(crossings.keys().next().unwrap().line, 0);
        let old_lane = crossings.values().next().unwrap().clone();
        assert_eq!(
            allocations(&terrain, &network, None, &positions, &[(0, a, b, old_lane)]).len(),
            1
        );
    }
    #[test]
    fn portal_paths_keep_old_lane_geometry_but_reverse_duplicates_share_one_crossing() {
        let a = Entity::from_bits(1);
        let b = Entity::from_bits(2);
        let positions = HashMap::from([(a, Vec2::new(-100., -80.)), (b, Vec2::new(100., 80.))]);
        let mut network = Network::default();
        network.lines[0].stops = vec![a, b];
        network.lines[1].stops = vec![b, a];
        let old = TrackPath::between(positions[&a], positions[&b]);
        let occupied = vec![(0, a, b, old.clone()), (0, b, a, old.reversed())];
        let physical = crossing_paths(&flat(), &network, None, &positions, &occupied);
        assert_eq!(physical.len(), 3);
        assert_eq!(
            allocations(&flat(), &network, None, &positions, &occupied).len(),
            2
        );
    }
}

#[cfg(test)]
mod bank_width_fallback_tests {
    use super::*;
    #[test]
    fn incomplete_width_profiles_use_the_constant_width_on_both_ends_of_every_bank() {
        let river = River {
            centers: vec![Vec2::ZERO, Vec2::new(100., 0.), Vec2::new(200., 0.)],
            half_width: 10.,
            widths: vec![80., 80.],
            ..default()
        };
        for (a, b) in river.banks() {
            assert_eq!(a.y.abs(), 10.);
            assert_eq!(b.y.abs(), 10.);
        }
    }
}

#[cfg(test)]
mod shore_crossing_tests {
    use super::*;
    #[test]
    fn narrow_channels_have_exact_portals_in_both_directions() {
        let river = River {
            centers: vec![Vec2::new(-10., 0.), Vec2::new(10., 0.)],
            ribbon: vec![
                [Vec2::new(-10., 0.2), Vec2::new(-10., 0.8)],
                [Vec2::new(10., 0.2), Vec2::new(10., 0.8)],
            ],
            ..default()
        };
        for (a, b, expected) in [
            (Vec2::ZERO, Vec2::new(0., 10.), [0.2, 0.8]),
            (Vec2::new(0., 10.), Vec2::ZERO, [9.2, 9.8]),
        ] {
            let path = TrackPath::from_points(vec![a, b]);
            let crossings = river.shore_crossings(&path);
            assert_eq!(crossings.len(), 2);
            for (actual, expected) in crossings.into_iter().zip(expected) {
                assert!((actual - expected).abs() < 0.0001);
            }
        }
        // Touching a bank vertex without entering water needs no portal.
        let tangent = TrackPath::from_points(vec![
            Vec2::new(-11., 0.2),
            Vec2::new(-10., 0.2),
            Vec2::new(-10., -1.),
        ]);
        assert!(river.shore_crossings(&tangent).is_empty());
    }
    #[test]
    fn island_shores_produce_separate_entry_and_exit_portals() {
        let river = crate::game::maps::CityMap::Paris.terrain().river.unwrap();
        let point = |y: f32| Vec2::new(670. - 600., 337.5 - y) * (800. / 675.);
        let path = TrackPath::from_points(vec![point(220.), point(510.)]);
        let crossings = river.shore_crossings(&path);
        assert_eq!(crossings.len(), 4);
        for distance in crossings {
            let p = path.sample(distance).0;
            assert!(
                river
                    .banks()
                    .any(|(a, b)| crate::game::islands::bank_distance(p, a, b) < 0.001)
            );
            assert_ne!(
                river.contains(path.sample(distance - 0.01).0),
                river.contains(path.sample(distance + 0.01).0)
            );
        }
    }
}

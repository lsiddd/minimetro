//! Cache the current line crossings independently from occupied retired tracks.
use super::{Terrain, TunnelKey, allocations};
use crate::game::{geometry::TrackPath, network::Network};
use bevy::prelude::*;
use std::collections::{HashMap, HashSet};

#[derive(Default)]
pub struct TunnelAllocationCache {
    base: Option<BaseTunnels>,
    occupied: Vec<OccupiedTunnel>,
}

struct BaseTunnels {
    terrain: Terrain,
    network: Network,
    positions: HashMap<Entity, Vec2>,
    keys: HashSet<TunnelKey>,
}

struct OccupiedTunnel {
    key: TunnelKey,
    points: Vec<Vec2>,
    crosses: bool,
}

fn point_bits(point: Vec2) -> [u32; 2] {
    [point.x.to_bits(), point.y.to_bits()]
}

fn same_points(first: &[Vec2], second: &[Vec2]) -> bool {
    // Identical paths dominate cache lookups. A non-short-circuit reduction
    // lets the compiler compare several coordinates per instruction.
    first.len() == second.len()
        && first.iter().zip(second).fold(true, |same, (a, b)| {
            same & (point_bits(*a) == point_bits(*b))
        })
}

pub(super) fn same_terrain(first: &Terrain, second: &Terrain) -> bool {
    match (&first.river, &second.river) {
        (None, None) => true,
        (Some(first), Some(second)) => {
            same_points(&first.centers, &second.centers)
                && first.half_width.to_bits() == second.half_width.to_bits()
                && first.widths.len() == second.widths.len()
                && first
                    .widths
                    .iter()
                    .zip(&second.widths)
                    .fold(true, |same, (a, b)| same & (a.to_bits() == b.to_bits()))
                && same_points(first.ribbon.as_flattened(), second.ribbon.as_flattened())
                && first.islands.len() == second.islands.len()
                && first
                    .islands
                    .iter()
                    .zip(&second.islands)
                    .all(|(first, second)| same_points(&first.outline, &second.outline))
        }
        _ => false,
    }
}

impl BaseTunnels {
    fn matches(
        &self,
        terrain: &Terrain,
        network: &Network,
        positions: &HashMap<Entity, Vec2>,
    ) -> bool {
        self.network.lines == network.lines
            && self.network.unlocked == network.unlocked
            && self.positions.len() == positions.len()
            && self.positions.iter().all(|(entity, point)| {
                positions
                    .get(entity)
                    .is_some_and(|other| point_bits(*point) == point_bits(*other))
            })
            && same_terrain(&self.terrain, terrain)
    }
}

impl TunnelAllocationCache {
    pub fn used(
        &mut self,
        terrain: &Terrain,
        network: &Network,
        positions: &HashMap<Entity, Vec2>,
        occupied: &[(usize, Entity, Entity, TrackPath)],
    ) -> usize {
        if self
            .base
            .as_ref()
            .is_none_or(|base| !base.matches(terrain, network, positions))
        {
            self.base = Some(BaseTunnels {
                terrain: terrain.clone(),
                network: network.clone(),
                positions: positions.clone(),
                keys: allocations(terrain, network, None, positions, &[])
                    .into_keys()
                    .collect(),
            });
            self.occupied.clear();
        }
        // Allocation deduplicates by line and undirected endpoints. An occupied
        // rail cannot add a tunnel when the current route already consumes it.
        let mut keys = self.base.as_ref().unwrap().keys.clone();
        let mut next = Vec::new();
        for (line, from, to, path) in occupied {
            let key = TunnelKey::new(*line, *from, *to);
            if keys.contains(&key) {
                continue;
            }
            let crosses = self
                .occupied
                .iter()
                .find(|entry| entry.key == key && same_points(&entry.points, path.points()))
                .map_or_else(
                    // Redrawing a route may clear this per-train list while the
                    // occupied physical rail still has exactly the same geometry.
                    || terrain.cached_needs_tunnel(path),
                    |entry| entry.crosses,
                );
            next.push(OccupiedTunnel {
                key,
                points: path.points().to_vec(),
                crosses,
            });
            if crosses {
                keys.insert(key);
            }
        }
        // Retain only current occupied paths; removed trains cannot grow this cache.
        self.occupied = next;
        keys.len()
    }
}

#[cfg(test)]
mod tunnel_cache_tests {
    use super::*;
    use crate::game::{geometry::TrackPath, islands::Island, terrain::River};

    fn flat_river() -> Terrain {
        Terrain {
            river: Some(River {
                centers: vec![Vec2::new(-1000., 0.), Vec2::new(1000., 0.)],
                ..default()
            }),
        }
    }

    #[test]
    fn cached_terrain_compares_exact_float_bits_and_both_banks() {
        let mut terrain = flat_river();
        let river = terrain.river.as_mut().unwrap();
        river.widths = vec![0., 1.];
        river.ribbon = vec![[Vec2::ZERO, Vec2::Y]; 17];
        river.ribbon[16][1].y = f32::from_bits(0x7fc0_0001);
        assert!(same_terrain(&terrain, &terrain.clone()));
        let mut other = terrain.clone();
        other.river.as_mut().unwrap().ribbon[16][1].y = f32::from_bits(0x7fc0_0002);
        assert!(!same_terrain(&terrain, &other));
        let mut other = terrain.clone();
        other.river.as_mut().unwrap().ribbon[0][0].x = -0.;
        assert!(!same_terrain(&terrain, &other));
        let mut other = terrain.clone();
        other.river.as_mut().unwrap().widths[0] = -0.;
        assert!(!same_terrain(&terrain, &other));
    }

    fn check(
        cache: &mut TunnelAllocationCache,
        terrain: &Terrain,
        network: &Network,
        positions: &HashMap<Entity, Vec2>,
        occupied: &[(usize, Entity, Entity, TrackPath)],
    ) -> usize {
        let expected = allocations(terrain, network, None, positions, occupied).len();
        assert_eq!(cache.used(terrain, network, positions, occupied), expected);
        expected
    }

    #[test]
    fn public_tunnel_cache_tracks_direct_geometry_changes_without_a_tick() {
        let (a, b) = (Entity::from_bits(1), Entity::from_bits(2));
        let mut positions =
            HashMap::from([(a, Vec2::new(-100., -80.)), (b, Vec2::new(100., -80.))]);
        let mut network = Network::default();
        network.lines[0].stops = vec![a, b];
        let mut terrain = flat_river();
        let mut cache = TunnelAllocationCache::default();
        assert_eq!(check(&mut cache, &terrain, &network, &positions, &[]), 0);
        positions.get_mut(&b).unwrap().y = 80.;
        assert_eq!(check(&mut cache, &terrain, &network, &positions, &[]), 1);
        network.lines[0].stops.clear();
        assert_eq!(check(&mut cache, &terrain, &network, &positions, &[]), 0);
        network.lines[0].stops = vec![a, b];
        assert_eq!(check(&mut cache, &terrain, &network, &positions, &[]), 1);
        positions.get_mut(&b).unwrap().y = -80.;
        terrain.river.as_mut().unwrap().widths = vec![100., 100.];
        assert_eq!(check(&mut cache, &terrain, &network, &positions, &[]), 1);
        terrain.river.as_mut().unwrap().widths.clear();
        assert_eq!(check(&mut cache, &terrain, &network, &positions, &[]), 0);
        terrain.river.as_mut().unwrap().half_width = 100.;
        assert_eq!(check(&mut cache, &terrain, &network, &positions, &[]), 1);
        terrain.river.as_mut().unwrap().half_width = 15.;
        for point in &mut terrain.river.as_mut().unwrap().centers {
            point.y = -80.;
        }
        assert_eq!(check(&mut cache, &terrain, &network, &positions, &[]), 1);
        terrain.river.as_mut().unwrap().islands.push(Island {
            outline: vec![
                Vec2::new(-200., -100.),
                Vec2::new(200., -100.),
                Vec2::new(200., -60.),
                Vec2::new(-200., -60.),
            ],
        });
        assert_eq!(check(&mut cache, &terrain, &network, &positions, &[]), 0);
        terrain.river.as_mut().unwrap().islands.clear();
        terrain.river.as_mut().unwrap().ribbon = vec![
            [Vec2::new(-1000., 200.), Vec2::new(-1000., 240.)],
            [Vec2::new(1000., 200.), Vec2::new(1000., 240.)],
        ];
        assert_eq!(check(&mut cache, &terrain, &network, &positions, &[]), 0);
        terrain.river = None;
        assert_eq!(check(&mut cache, &terrain, &network, &positions, &[]), 0);
    }

    #[test]
    fn public_tunnel_cache_merges_current_routes_and_occupied_old_paths() {
        let (a, b) = (Entity::from_bits(1), Entity::from_bits(2));
        let positions = HashMap::from([(a, Vec2::new(-100., -80.)), (b, Vec2::new(100., -80.))]);
        let mut network = Network::default();
        network.lines[0].stops = vec![a, b];
        let terrain = flat_river();
        let mut cache = TunnelAllocationCache::default();
        let wet = TrackPath::from_points(vec![positions[&a], Vec2::new(0., 80.), positions[&b]]);
        let dry = TrackPath::between(positions[&a], positions[&b]);
        let mut occupied = vec![(0, a, b, wet.clone())];
        assert_eq!(
            check(&mut cache, &terrain, &network, &positions, &occupied),
            1
        );
        occupied.push((0, a, b, dry.clone()));
        assert_eq!(
            check(&mut cache, &terrain, &network, &positions, &occupied),
            1
        );
        occupied.reverse();
        assert_eq!(
            check(&mut cache, &terrain, &network, &positions, &occupied),
            1
        );
        occupied.push((1, a, b, wet));
        assert_eq!(
            check(&mut cache, &terrain, &network, &positions, &occupied),
            2
        );
        occupied = vec![(0, a, b, dry)];
        assert_eq!(
            check(&mut cache, &terrain, &network, &positions, &occupied),
            0
        );
        assert_eq!(check(&mut cache, &terrain, &network, &positions, &[]), 0);
    }
    #[test]
    fn retired_rail_stays_a_physical_crossing_after_redraw_and_terrain_change() {
        let (a, b) = (Entity::from_bits(13), Entity::from_bits(14));
        let london = crate::game::maps::CityMap::London.terrain();
        let river = london.river.as_ref().unwrap();
        let [x, y] = river.section(river.ribbon.len() / 2);
        let wet = TrackPath::from_points(vec![x, y]);
        let dry = TrackPath::from_points(vec![Vec2::splat(9000.), Vec2::splat(9010.)]);
        let mut shifted = london.clone();
        for point in shifted.river.as_mut().unwrap().ribbon.iter_mut().flatten() {
            *point += Vec2::splat(10000.);
        }
        let mut cache = TunnelAllocationCache::default();
        let mut network = Network::default();
        let positions = HashMap::from([(a, Vec2::splat(9000.)), (b, Vec2::splat(9010.))]);
        for terrain in [&london, &shifted, &london] {
            for redraw in [false, true, false] {
                network.lines[0].stops = if redraw { vec![a, b] } else { vec![] };
                for old in [&wet, &dry] {
                    let occupied = vec![(0, a, b, old.clone()), (0, b, a, dry.clone())];
                    // Use the scalar predicate directly, bypassing both caches.
                    let expected =
                        usize::from(terrain.needs_tunnel(old) || terrain.needs_tunnel(&dry));
                    assert_eq!(
                        cache.used(terrain, &network, &positions, &occupied),
                        expected
                    );
                }
            }
        }
        assert!(london.needs_tunnel(&wet) && !shifted.needs_tunnel(&wet));
    }
}

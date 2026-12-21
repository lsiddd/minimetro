//! Consecutive route edits share most physical paths, including occupied rails.
//! Reuse only the geometric predicate. Train ownership and allocations stay live.
use super::{Terrain, TunnelQuery, allocation_cache::same_terrain};
use crate::game::{geometry::TrackPath, maps::CityMap};
use bevy::platform::collections::HashMap;
use std::{cell::RefCell, sync::OnceLock};

fn map_terrain(city: CityMap) -> &'static Terrain {
    static MAPS: [OnceLock<Terrain>; CityMap::COUNT] = [const { OnceLock::new() }; CityMap::COUNT];
    MAPS[city.index()].get_or_init(|| city.terrain())
}

pub fn public_tunnel_query(city: CityMap) -> &'static TunnelQuery<'static> {
    static QUERIES: [OnceLock<TunnelQuery<'static>>; CityMap::COUNT] =
        [const { OnceLock::new() }; CityMap::COUNT];
    QUERIES[city.index()].get_or_init(|| TunnelQuery::indexed(map_terrain(city)))
}

#[derive(Default)]
struct PathCache {
    terrain: Option<Terrain>,
    indexed: Option<&'static TunnelQuery<'static>>,
    bits: Vec<[u32; 2]>,
    entries: HashMap<Vec<[u32; 2]>, bool>,
}
thread_local! { static CACHE: RefCell<PathCache> = RefCell::default(); }
pub(super) fn with_crossings<T>(
    terrain: &Terrain,
    visit: impl FnOnce(&mut dyn FnMut(&TrackPath) -> bool) -> T,
) -> T {
    CACHE.with_borrow_mut(|cache| {
        if !cache
            .terrain
            .as_ref()
            .is_some_and(|t| same_terrain(t, terrain))
        {
            cache.indexed = same_terrain(terrain, map_terrain(CityMap::London))
                .then(|| public_tunnel_query(CityMap::London));
            cache.terrain = Some(terrain.clone());
            cache.entries.clear();
        }
        let mut query = None;
        let bits = &mut cache.bits;
        visit(&mut |path| {
            bits.clear();
            bits.extend(path.points().iter().map(|p| [p.x.to_bits(), p.y.to_bits()]));
            if let Some(&v) = cache.entries.get(bits.as_slice()) {
                return v;
            }
            let v = match cache.indexed {
                Some(indexed) => indexed.needs_tunnel(path),
                None => query
                    .get_or_insert_with(|| TunnelQuery::new(terrain))
                    .needs_tunnel(path),
            };
            if cache.entries.len() >= 4096 {
                cache.entries.clear();
            }
            cache.entries.insert(bits.clone(), v);
            v
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::maps::CityMap;
    use bevy::prelude::Vec2;
    #[test]
    fn geometry_and_terrain_determine_every_cache_hit() {
        let london = CityMap::London.terrain();
        let river = london.river.as_ref().unwrap();
        let [a, b] = river.section(river.ribbon.len() / 2);
        let across = TrackPath::from_points(vec![a, b]);
        let reverse = TrackPath::from_points(vec![b, a]);
        let dry = TrackPath::from_points(vec![Vec2::splat(9000.), Vec2::splat(9001.)]);
        let mut moved = london.clone();
        for p in moved.river.as_mut().unwrap().ribbon.iter_mut().flatten() {
            *p += Vec2::splat(10000.);
        }
        for terrain in [&london, &london, &moved, &Terrain::default(), &london] {
            with_crossings(terrain, |check| {
                for p in [&across, &dry, &reverse, &across] {
                    assert_eq!(check(p), terrain.needs_tunnel(p));
                }
            });
        }
        assert!(london.needs_tunnel(&across));
    }
}

//! Batched river-bank predicates for consumers querying many paths at once.
use super::{River, Terrain};
use crate::game::geometry::TrackPath;
use bevy::prelude::*;

const BANK_LANES: usize = 4;
const PARALLEL_EPSILON: f32 = 0.00001;

struct BankBatch {
    x: Vec4,
    y: Vec4,
    dx: Vec4,
    dy: Vec4,
}

impl BankBatch {
    fn new(banks: &[(Vec2, Vec2)]) -> Self {
        let starts = std::array::from_fn::<_, BANK_LANES, _>(|index| {
            banks.get(index).map_or(Vec2::ZERO, |(start, _)| *start)
        });
        let directions = std::array::from_fn::<_, BANK_LANES, _>(|index| {
            banks
                .get(index)
                .map_or(Vec2::ZERO, |(start, end)| *end - *start)
        });
        Self {
            x: Vec4::from_array(starts.map(|point| point.x)),
            y: Vec4::from_array(starts.map(|point| point.y)),
            dx: Vec4::from_array(directions.map(|point| point.x)),
            dy: Vec4::from_array(directions.map(|point| point.y)),
        }
    }

    fn intersects(&self, start: Vec2, end: Vec2) -> bool {
        let direction = end - start;
        let dx = Vec4::splat(direction.x);
        let dy = Vec4::splat(direction.y);
        let denominator = dx * self.dy - dy * self.dx;
        let x = self.x - Vec4::splat(start.x);
        let y = self.y - Vec4::splat(start.y);
        // Keep the scalar predicate's arithmetic and tolerances lane by lane.
        // Padded lanes have zero direction, so the parallel mask excludes them.
        let t = (x * self.dy - y * self.dx) / denominator;
        let u = (x * dy - y * dx) / denominator;
        (denominator.abs().cmpge(Vec4::splat(PARALLEL_EPSILON))
            & t.cmpge(Vec4::ZERO)
            & t.cmple(Vec4::ONE)
            & u.cmpge(Vec4::ZERO)
            & u.cmple(Vec4::ONE))
        .any()
    }
}

pub(crate) struct TunnelQuery<'a> {
    river: Option<&'a River>,
    banks: Vec<BankBatch>,
}

impl<'a> TunnelQuery<'a> {
    pub fn new(terrain: &'a Terrain) -> Self {
        let river = terrain.river.as_ref();
        let banks: Vec<_> = river.into_iter().flat_map(River::banks).collect();
        Self {
            river,
            banks: banks.chunks(BANK_LANES).map(BankBatch::new).collect(),
        }
    }

    pub fn needs_tunnel(&self, path: &TrackPath) -> bool {
        self.river.is_some_and(|river| {
            path.points.iter().any(|point| river.contains(*point))
                || path.points.windows(2).any(|track| {
                    self.banks
                        .iter()
                        .any(|banks| banks.intersects(track[0], track[1]))
                })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{maps::CityMap, terrain::segments_intersect};

    #[test]
    fn bank_lanes_match_scalar_predicates_at_degenerate_and_near_parallel_boundaries() {
        let values = [-1000., -1., -0.0001, 0., 0.0001, 1., 1000.];
        for x in values {
            for y in values {
                let banks = [
                    (Vec2::ZERO, Vec2::new(x, y)),
                    (Vec2::new(x, y), Vec2::new(x + 1., y)),
                    (Vec2::new(x, y), Vec2::new(x + 1., y + 0.00001)),
                    (Vec2::new(x, y), Vec2::new(x, y)),
                ];
                for count in 1..=BANK_LANES {
                    let batch = BankBatch::new(&banks[..count]);
                    for a in [Vec2::ZERO, Vec2::new(x, -y), Vec2::new(-x, y)] {
                        for b in [a, Vec2::ONE, Vec2::new(-x, -y)] {
                            assert_eq!(
                                batch.intersects(a, b),
                                banks[..count]
                                    .iter()
                                    .any(|(c, d)| segments_intersect(a, b, *c, *d))
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn prepared_queries_match_scalar_river_geometry_on_every_map() {
        for map in CityMap::ALL {
            let terrain = map.terrain();
            let query = TunnelQuery::new(&terrain);
            let mut state = 71_u64;
            let mut coordinate = || {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((state >> 32) as u32 as f32 / u32::MAX as f32 - 0.5) * 2000.
            };
            for _ in 0..500 {
                let points = (0..3)
                    .map(|_| Vec2::new(coordinate(), coordinate()))
                    .collect();
                let path = TrackPath::from_points(points);
                assert_eq!(
                    query.needs_tunnel(&path),
                    terrain.needs_tunnel(&path),
                    "{map:?}"
                );
            }
            if let Some(river) = &terrain.river {
                for (a, b) in river.banks().step_by(7) {
                    let path = TrackPath::from_points(vec![a, b]);
                    assert_eq!(
                        query.needs_tunnel(&path),
                        terrain.needs_tunnel(&path),
                        "{map:?}"
                    );
                }
            }
        }
        let terrain = Terrain::default();
        assert!(
            !TunnelQuery::new(&terrain).needs_tunnel(&TrackPath::between(Vec2::ZERO, Vec2::ONE))
        );
    }
}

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

/// Four river triangles evaluated with the same directed side tests as river_ribbon::contains.
struct RibbonTriangles {
    sides: [BankBatch; 3],
    area: Vec4,
}

impl RibbonTriangles {
    fn new(triangles: &[[Vec2; 3]]) -> Self {
        let triangles = std::array::from_fn::<_, BANK_LANES, _>(|i| {
            triangles.get(i).copied().unwrap_or([Vec2::ZERO; 3])
        });
        let sides =
            std::array::from_fn(|i| BankBatch::new(&triangles.map(|t| (t[i], t[(i + 1) % 3]))));
        let area = Vec4::from_array(triangles.map(|[a, b, c]| (b - a).perp_dot(c - a).abs()));
        Self { sides, area }
    }

    fn contains(&self, p: Vec2) -> bool {
        let x = Vec4::splat(p.x);
        let y = Vec4::splat(p.y);
        let side = |s: &BankBatch| s.dx * (y - s.y) - s.dy * (x - s.x);
        let [ab, bc, ca] = &self.sides;
        let (a, b, c) = (side(ab), side(bc), side(ca));
        let epsilon = Vec4::splat(0.0001);
        let positive = a.cmpge(-epsilon) & b.cmpge(-epsilon) & c.cmpge(-epsilon);
        let negative = a.cmple(epsilon) & b.cmple(epsilon) & c.cmple(epsilon);
        ((!self.area.cmplt(Vec4::splat(0.00001))) & (positive | negative)).any()
    }
}

pub struct TunnelQuery<'a> {
    river: Option<&'a River>,
    banks: Vec<BankBatch>,
    ribbon: Vec<RibbonTriangles>,
}

impl<'a> TunnelQuery<'a> {
    pub fn new(terrain: &'a Terrain) -> Self {
        let river = terrain.river.as_ref();
        let banks: Vec<_> = river.into_iter().flat_map(River::banks).collect();
        let ribbon = if cfg!(any(target_feature = "neon", target_feature = "sse2")) {
            let triangles: Vec<_> = river
                .into_iter()
                .flat_map(|r| r.ribbon.windows(2))
                .flat_map(|sections| {
                    let [a, b] = sections[0];
                    let [c, d] = sections[1];
                    [[a, c, b], [b, c, d]]
                })
                .collect();
            triangles
                .chunks(BANK_LANES)
                .map(RibbonTriangles::new)
                .collect()
        } else {
            Vec::new()
        };
        Self {
            river,
            banks: banks.chunks(BANK_LANES).map(BankBatch::new).collect(),
            ribbon,
        }
    }

    fn in_water(&self, river: &River, p: Vec2) -> bool {
        if self.ribbon.is_empty() {
            return river.contains(p);
        }
        self.ribbon.iter().any(|triangles| triangles.contains(p))
            && !river.islands.iter().any(|island| island.contains(p))
    }

    pub fn needs_tunnel(&self, path: &TrackPath) -> bool {
        self.river.is_some_and(|river| {
            path.points()
                .iter()
                .any(|point| self.in_water(river, *point))
                || path.points().windows(2).any(|track| {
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
    fn triangle_lanes_match_padded_collinear_reversed_and_boundary_cases() {
        use crate::game::river_ribbon::contains;
        // Use doubled final vertices so each two-section ribbon consists of a single
        // arbitrary triangle plus one degenerate triangle.
        let zero = Vec2::ZERO;
        for b in [zero, Vec2::X, -Vec2::X, Vec2::new(1240., -870.)] {
            for c in [
                zero,
                Vec2::X,
                Vec2::Y,
                Vec2::new(2., 0.00001_f32.next_down()),
                Vec2::new(2., 0.00001),
                Vec2::new(2., 0.00001_f32.next_up()),
                Vec2::new(2., 0.00012),
                Vec2::new(-85., 224.),
                -b,
            ] {
                for corners in [[zero, b, c], [b, zero, c], [zero, c, b]] {
                    let [u, v, w] = corners;
                    let sections = [[u, w], [v, w]];
                    for n in 1..=BANK_LANES {
                        let mut triangles = [[zero; 3]; BANK_LANES];
                        triangles[n - 1] = corners;
                        let batch = RibbonTriangles::new(&triangles[..n]);
                        for origin in [
                            u,
                            v,
                            w,
                            (u + v) * 0.5,
                            (u + w) * 0.5,
                            (v + w) * 0.5,
                            (u + v + w) / 3.,
                            Vec2::splat(11000.),
                        ] {
                            for d in [
                                -0.0001_f32.next_up(),
                                -0.0001,
                                -0.0001_f32.next_down(),
                                0.,
                                0.0001_f32.next_down(),
                                0.0001,
                                0.0001_f32.next_up(),
                            ] {
                                for q in [
                                    origin + Vec2::X * d,
                                    origin + Vec2::Y * d,
                                    origin + Vec2::splat(d),
                                ] {
                                    assert_eq!(
                                        batch.contains(q),
                                        contains(&sections, q),
                                        "triangle {corners:?} at {q:?}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn prepared_ribbons_match_the_scalar_test_at_and_around_each_bank_vertex() {
        for city in CityMap::ALL {
            let terrain = city.terrain();
            let Some(river) = terrain.river.as_ref() else {
                continue;
            };
            let query = TunnelQuery::new(&terrain);
            for pair in river.ribbon.windows(2) {
                let [a, b] = pair[0];
                let [c, d] = pair[1];
                for p in [
                    a,
                    b,
                    c,
                    d,
                    (a + c) * 0.5,
                    (b + d) * 0.5,
                    (a + b + c) / 3.0,
                    (b + c + d) / 3.0,
                ] {
                    for x in [p.x.next_down(), p.x, p.x.next_up()] {
                        for y in [p.y.next_down(), p.y, p.y.next_up()] {
                            let q = Vec2::new(x, y);
                            assert_eq!(
                                query.in_water(river, q),
                                river.contains(q),
                                "{city:?} at {q:?}"
                            );
                        }
                    }
                }
            }
        }
    }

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

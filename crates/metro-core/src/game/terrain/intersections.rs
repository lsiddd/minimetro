//! Batched river-bank predicates for consumers querying many paths at once.
use super::{River, Terrain};
use crate::game::geometry::TrackPath;
use bevy::prelude::*;

const BANK_LANES: usize = 4;
const PARALLEL_EPSILON: f32 = 0.00001;
const SIDE_EPSILON: f32 = 0.0001;
const CELL: i32 = 32;
const RADIUS: i32 = 32;
// Include samples of parallel (8 units) and partially shared lanes (6 units).
const SHORT_SEGMENT: f32 = 10.;
const BANK_LIMIT: f32 = 8192.;
const DIAGONAL_TOLERANCE: f32 = 1. / 8192.;
const DIRECTIONS: usize = 4;

struct Candidates {
    triangles: Vec<usize>,
    banks: Vec<usize>,
}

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

    fn side(&self, p: Vec2) -> Vec4 {
        self.dx * (Vec4::splat(p.y) - self.y) - self.dy * (Vec4::splat(p.x) - self.x)
    }

    // Each side test is monotone in each coordinate, including the f32 rounding.
    fn side_range(&self, min: Vec2, max: Vec2) -> (Vec4, Vec4) {
        let a = self.side(min);
        let b = self.side(max);
        let c = self.side(Vec2::new(min.x, max.y));
        let d = self.side(Vec2::new(max.x, min.y));
        (a.min(b).min(c).min(d), a.max(b).max(c).max(d))
    }

    fn may_intersect(&self, min: Vec2, max: Vec2) -> bool {
        // The numerator of t is side(start). Bound |denominator| for the short
        // segments of a sampled lane. Division retains the test's rounding at 1.
        let (low, high) = self.side_range(min, max);
        let span = Vec4::splat(SHORT_SEGMENT);
        let bound = span * self.dy.abs() + span * self.dx.abs();
        let nearest = low.max(-high).max(Vec4::ZERO);
        (bound.cmpge(Vec4::splat(PARALLEL_EPSILON)) & (nearest / bound).cmple(Vec4::ONE)).any()
    }

    fn near_projection(&self, axis: usize, min: f32) -> bool {
        let projection = [self.y, self.x, self.x - self.y, self.x + self.y][axis];
        // For a hit, |u| <= 1 bounds the normal distance from the bank start
        // by |dx| + |dy|. With coordinates <= 8192 and cell queries <= 1024,
        // projecting an almost diagonal segment adds at most 18432/8192 units.
        // Four units also enclose the f32 product, difference and division errors.
        let span = self.dx.abs() + self.dy.abs() + Vec4::splat(4.);
        (projection.cmpge(Vec4::splat(min) - span)
            & projection.cmple(Vec4::splat(min + CELL as f32) + span))
        .any()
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

    fn may_contain(&self, min: Vec2, max: Vec2) -> bool {
        let epsilon = Vec4::splat(SIDE_EPSILON);
        let mut positive = self.area.cmpge(Vec4::splat(0.00001));
        let mut negative = positive;
        for side in &self.sides {
            let (low, high) = side.side_range(min, max);
            positive &= high.cmpge(-epsilon);
            negative &= low.cmple(epsilon);
        }
        (positive | negative).any()
    }

    fn contains(&self, p: Vec2) -> bool {
        let [ab, bc, ca] = &self.sides;
        let (a, b, c) = (ab.side(p), bc.side(p), ca.side(p));
        let epsilon = Vec4::splat(SIDE_EPSILON);
        let positive = a.cmpge(-epsilon) & b.cmpge(-epsilon) & c.cmpge(-epsilon);
        let negative = a.cmple(epsilon) & b.cmple(epsilon) & c.cmple(epsilon);
        ((!self.area.cmplt(Vec4::splat(0.00001))) & (positive | negative)).any()
    }
}

pub struct TunnelQuery<'a> {
    river: Option<&'a River>,
    banks: Vec<BankBatch>,
    ribbon: Vec<RibbonTriangles>,
    grid: Vec<Candidates>,
    strips: [Vec<Vec<usize>>; DIRECTIONS],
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
            grid: Vec::new(),
            strips: Default::default(),
        }
    }

    /// Build a candidate index only for long-lived queries on the same terrain.
    pub fn indexed(terrain: &'a Terrain) -> Self {
        let mut query = Self::new(terrain);
        if query.ribbon.is_empty()
            || query.banks.iter().any(|b| {
                [b.x, b.y, b.dx, b.dy]
                    .into_iter()
                    .any(|v| !v.is_finite() || v.abs().max_element() > BANK_LIMIT)
            })
        {
            return query;
        }
        for (axis, strips) in query.strips.iter_mut().enumerate() {
            for i in -2 * RADIUS..2 * RADIUS {
                strips.push(
                    (0..query.banks.len())
                        .filter(|&j| query.banks[j].near_projection(axis, (i * CELL) as f32))
                        .collect(),
                );
            }
        }
        for y in -RADIUS..RADIUS {
            for x in -RADIUS..RADIUS {
                let min = Vec2::new((x * CELL) as f32, (y * CELL) as f32);
                let max = min + Vec2::splat(CELL as f32);
                query.grid.push(Candidates {
                    triangles: (0..query.ribbon.len())
                        .filter(|&i| query.ribbon[i].may_contain(min, max))
                        .collect(),
                    banks: (0..query.banks.len())
                        .filter(|&i| query.banks[i].may_intersect(min, max))
                        .collect(),
                });
            }
        }
        query
    }

    fn candidates(&self, p: Vec2) -> Option<&Candidates> {
        if self.grid.is_empty() || !p.abs().cmplt(Vec2::splat((RADIUS * CELL) as f32)).all() {
            return None;
        }
        let x = (p.x.floor() as i32).div_euclid(CELL) + RADIUS;
        let y = (p.y.floor() as i32).div_euclid(CELL) + RADIUS;
        self.grid.get((y * RADIUS * 2 + x) as usize)
    }

    fn bank_candidates(&self, start: Vec2, end: Vec2) -> Option<&[usize]> {
        let cell = self.candidates(start)?;
        let d = end - start;
        let size = d.abs().max_element();
        if !d.is_finite() || size > BANK_LIMIT {
            return None;
        }
        if size <= SHORT_SEGMENT {
            return Some(&cell.banks);
        }
        let (axis, projection) = if d.y == 0. {
            (0, start.y)
        } else if d.x == 0. {
            (1, start.x)
        } else if (d.x.abs() - d.y.abs()).abs() <= size * DIAGONAL_TOLERANCE {
            if d.x.signum() == d.y.signum() {
                (2, start.x - start.y)
            } else {
                (3, start.x + start.y)
            }
        } else {
            return None;
        };
        let strip = (projection.floor() as i32).div_euclid(CELL) + 2 * RADIUS;
        self.strips[axis].get(strip as usize).map(Vec::as_slice)
    }

    fn in_water(&self, river: &River, p: Vec2) -> bool {
        if self.ribbon.is_empty() {
            return river.contains(p);
        }
        self.candidates(p).map_or_else(
            || self.ribbon.iter().any(|triangles| triangles.contains(p)),
            |c| c.triangles.iter().any(|&i| self.ribbon[i].contains(p)),
        ) && !river.islands.iter().any(|island| island.contains(p))
    }

    fn crosses_bank(&self, a: Vec2, b: Vec2) -> bool {
        if let Some(c) = self.bank_candidates(a, b) {
            c.iter().any(|&i| self.banks[i].intersects(a, b))
        } else {
            self.banks.iter().any(|banks| banks.intersects(a, b))
        }
    }

    pub fn needs_tunnel(&self, path: &TrackPath) -> bool {
        self.river.is_some_and(|river| {
            path.points()
                .iter()
                .any(|point| self.in_water(river, *point))
                || path
                    .points()
                    .windows(2)
                    .any(|p| self.crosses_bank(p[0], p[1]))
        })
    }

    /// Both directions share corner samples. Length accumulation and bank
    /// intersection tests retain each direction's floating-point order.
    pub fn direct_pair(&self, a: Vec2, b: Vec2) -> [(f32, bool); 2] {
        let points = TrackPath::direct_points(a, b);
        let count = points.len();
        let path = TrackPath::from_points(points);
        let points = path.points();
        if points.len() != count {
            // Deduplication keeps the first point of each run in travel order.
            let back = TrackPath::between(b, a);
            return [
                (path.length(), self.needs_tunnel(&path)),
                (back.length(), self.needs_tunnel(&back)),
            ];
        }
        let reverse = points
            .windows(2)
            .rev()
            .fold(0., |sum, p| sum + p[1].distance(p[0]));
        let mut result = [(path.length(), false), (reverse, false)];
        if let Some(river) = self.river {
            let wet = points.iter().any(|&p| self.in_water(river, p));
            result[0].1 = wet || points.windows(2).any(|p| self.crosses_bank(p[0], p[1]));
            result[1].1 = wet
                || points
                    .windows(2)
                    .rev()
                    .any(|p| self.crosses_bank(p[1], p[0]));
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{maps::CityMap, terrain::segments_intersect};

    #[test]
    fn direct_pairs_preserve_directed_rounding_and_point_deduplication() {
        let terrain = CityMap::London.terrain();
        let query = TunnelQuery::new(&terrain);
        let points = [
            Vec2::ZERO,
            Vec2::new(0.0005, 0.0005),
            Vec2::new(0.003, 10.),
            Vec2::new(-298.125, -120.84),
            Vec2::new(264.75, 116.125),
            Vec2::new(-52., 65.),
        ];
        for a in points {
            for b in points {
                let expected = [(a, b), (b, a)].map(|(from, to)| {
                    let path = TrackPath::between(from, to);
                    (path.length(), query.needs_tunnel(&path))
                });
                assert_eq!(query.direct_pair(a, b), expected);
            }
        }
    }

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
    fn indexed_crossings_match_exhaustive_queries_at_cell_edges_and_tangencies() {
        let terrain = CityMap::London.terrain();
        let query = TunnelQuery::indexed(&terrain);
        let exhaustive = TunnelQuery::new(&terrain);
        let check = |path: TrackPath| {
            assert_eq!(
                query.needs_tunnel(&path),
                exhaustive.needs_tunnel(&path),
                "{path:?}"
            );
        };
        for (a, b) in terrain.river.as_ref().unwrap().banks().step_by(5) {
            let center = (a + b) * 0.5;
            for delta in [
                Vec2::X * SHORT_SEGMENT,
                Vec2::Y * SHORT_SEGMENT.next_up(),
                Vec2::X * 700.,
                Vec2::Y * 700.,
                Vec2::new(512., 512. * (1. - DIAGONAL_TOLERANCE)),
                Vec2::new(-512., 512. * (1. - DIAGONAL_TOLERANCE)),
                Vec2::splat(-1024.),
            ] {
                let (start, end) = (center - delta * 0.5, center + delta * 0.5);
                if let Some(indices) = query.bank_candidates(start, end) {
                    for (i, banks) in query.banks.iter().enumerate() {
                        if banks.intersects(start, end) {
                            assert!(indices.contains(&i), "{start:?} → {end:?}");
                        }
                    }
                }
            }
            for p in [a, (a + b) * 0.5] {
                for y in [p.y.next_down(), p.y, p.y.next_up()] {
                    let q = Vec2::new(p.x, y);
                    check(TrackPath::from_points(vec![q, q]));
                    check(TrackPath::from_points(vec![q, q + (b - a) * 0.1]));
                }
            }
        }
        for i in -RADIUS..=RADIUS {
            let edge = (i * CELL) as f32;
            for x in [edge.next_down(), edge, edge.next_up()] {
                let p = Vec2::new(x, -edge);
                check(TrackPath::from_points(vec![p, p - Vec2::splat(4.)]));
            }
        }
        for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            check(TrackPath::from_points(vec![Vec2::splat(x), Vec2::ZERO]));
        }
        let mut state = 123_u64;
        let mut point = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            Vec2::new((state >> 32) as i32 as f32, state as i32 as f32) * (1100. / i32::MAX as f32)
        };
        for _ in 0..1024 {
            check(TrackPath::between(point(), point()));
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

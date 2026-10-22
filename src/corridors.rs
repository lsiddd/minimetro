//! Geometric corridor discovery and memoized lane geometry, including partial overlaps.
use crate::{
    geometry::{TrackPath, route_points},
    network::Network,
    tracks::LANE_SPACING,
};
use bevy::prelude::*;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, VecDeque},
    sync::Arc,
};
type EdgeKey = (usize, Entity, Entity);
#[derive(Clone, PartialEq, Eq)]
struct StopSignature {
    entity: Entity,
    position: Option<(u32, u32)>,
}
#[derive(Clone, PartialEq, Eq)]
struct LineSignature {
    closed: bool,
    stops: Vec<StopSignature>,
}
#[derive(Clone, PartialEq, Eq)]
struct Signature {
    unlocked: usize,
    lines: Vec<LineSignature>,
}
#[derive(Default)]
pub(crate) struct LayoutMemo {
    entries: VecDeque<(Signature, Arc<Layout>)>,
}
impl std::fmt::Debug for LayoutMemo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LayoutMemo")
            .field("entries", &self.entries.len())
            .finish()
    }
}
#[derive(Default)]
struct Layout {
    paths: HashMap<EdgeKey, (Entity, TrackPath)>,
}
fn key(line: usize, a: Entity, b: Entity) -> EdgeKey {
    if a.to_bits() <= b.to_bits() {
        (line, a, b)
    } else {
        (line, b, a)
    }
}
pub(crate) fn path_for(
    network: &Network,
    line: usize,
    from: Entity,
    to: Entity,
    position: impl Fn(Entity) -> Option<Vec2>,
) -> Option<TrackPath> {
    let (start, end) = (position(from)?, position(to)?);
    if !start.is_finite() || !end.is_finite() {
        return None;
    }
    let mut positions = HashMap::new();
    let lines = network
        .lines
        .iter()
        .map(|route| {
            let stops = route
                .stops
                .iter()
                .map(|entity| {
                    let point = position(*entity).filter(|point| point.is_finite());
                    if let Some(point) = point {
                        positions.insert(*entity, point);
                    }
                    StopSignature {
                        entity: *entity,
                        position: point.map(|point| (point.x.to_bits(), point.y.to_bits())),
                    }
                })
                .collect();
            LineSignature {
                closed: route.closed,
                stops,
            }
        })
        .collect();
    let signature = Signature {
        unlocked: network.unlocked,
        lines,
    };
    let cached = network
        .track_cache
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .entries
        .iter()
        .find(|(stored, _)| *stored == signature)
        .map(|(_, layout)| layout.clone());
    let layout = cached.unwrap_or_else(|| {
        let layout = Arc::new(build(network, &positions));
        let mut cache = network
            .track_cache
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        cache.entries.push_back((signature, layout.clone()));
        while cache.entries.len() > 8 {
            cache.entries.pop_front();
        }
        layout
    });
    layout
        .paths
        .get(&key(line, from, to))
        .map(|(origin, path)| {
            if *origin == from {
                path.clone()
            } else {
                path.reversed()
            }
        })
        .or_else(|| Some(TrackPath::between(start, end)))
}
struct Edge {
    line: usize,
    from: Entity,
    to: Entity,
    control: [Vec2; 3],
    base: TrackPath,
}
impl Edge {
    fn same_connection(&self, other: &Self) -> bool {
        key(0, self.from, self.to) == key(0, other.from, other.to)
    }
}
fn straight_overlap(a: &[Vec2], b: &[Vec2]) -> bool {
    let ab = a[1] - a[0];
    let cd = b[1] - b[0];
    if ab.length() < 0.001 || cd.length() < 0.001 {
        return false;
    }
    let direction = ab.normalize();
    if direction.perp_dot(cd.normalize()).abs() > 0.001
        || direction.perp_dot(b[0] - a[0]).abs() > 1.5
    {
        return false;
    }
    let x = (b[0] - a[0]).dot(direction);
    let y = (b[1] - a[0]).dot(direction);
    (ab.length().min(x.max(y)) - 0.0_f32.max(x.min(y))) >= 24.
}
fn potential(a: &Edge, b: &Edge) -> bool {
    a.same_connection(b)
        || a.control
            .windows(2)
            .any(|x| b.control.windows(2).any(|y| straight_overlap(x, y)))
        || (a.control[1].distance(b.control[1]) < 1.5
            && (a.control[1] - a.control[0])
                .normalize_or_zero()
                .dot((b.control[1] - b.control[0]).normalize_or_zero())
                .abs()
                > 0.999
            && (a.control[2] - a.control[1])
                .normalize_or_zero()
                .dot((b.control[2] - b.control[1]).normalize_or_zero())
                .abs()
                > 0.999)
}
fn overlap_ranges(a: &TrackPath, b: &TrackPath) -> Vec<(f32, f32)> {
    let mut ranges = Vec::new();
    let mut start = None;
    let mut previous = 0.;
    for distance in a.sample_distances(6.) {
        let (other, error) = b.project(a.sample(distance).0);
        let matches = error <= 1.5 && a.tangent(distance).dot(b.tangent(other)).abs() >= 0.985;
        if matches {
            if start.is_none() {
                start = Some(distance);
            }
        } else if let Some(start) = start.take()
            && previous - start >= 18.
        {
            ranges.push((start, previous));
        }
        previous = distance;
    }
    if let Some(start) = start
        && previous - start >= 18.
    {
        ranges.push((start, previous));
    }
    ranges
}
struct Neighbour {
    index: usize,
    ranges: Vec<(f32, f32)>,
}
fn build(network: &Network, positions: &HashMap<Entity, Vec2>) -> Layout {
    let mut edges = Vec::new();
    let mut seen = BTreeSet::new();
    for (line, route) in network.lines.iter().enumerate().take(network.unlocked) {
        let mut stops = route.stops.clone();
        if route.closed
            && let Some(first) = stops.first().copied()
        {
            stops.push(first);
        }
        for pair in stops.windows(2) {
            if !seen.insert(key(line, pair[0], pair[1])) {
                continue;
            }
            let (Some(a), Some(b)) = (positions.get(&pair[0]), positions.get(&pair[1])) else {
                continue;
            };
            let reverse =
                a.x.total_cmp(&b.x)
                    .then(a.y.total_cmp(&b.y))
                    .then(pair[0].to_bits().cmp(&pair[1].to_bits()))
                    .is_gt();
            let (from, to, start, end) = if reverse {
                (pair[1], pair[0], *b, *a)
            } else {
                (pair[0], pair[1], *a, *b)
            };
            edges.push(Edge {
                line,
                from,
                to,
                control: route_points(start, end),
                base: TrackPath::between(start, end),
            });
        }
    }
    let mut candidates = vec![Vec::new(); edges.len()];
    for a in 0..edges.len() {
        for b in a + 1..edges.len() {
            if edges[a].line != edges[b].line && potential(&edges[a], &edges[b]) {
                candidates[a].push(b);
                candidates[b].push(a);
            }
        }
    }
    for (index, neighbours) in candidates.iter().enumerate() {
        let lines = neighbours
            .iter()
            .map(|other| edges[*other].line)
            .chain([edges[index].line])
            .collect::<BTreeSet<_>>();
        edges[index].base = TrackPath::rounded(
            edges[index].control[0],
            edges[index].control[2],
            16. + (lines.len() - 1) as f32 * 0.5 * LANE_SPACING,
        );
    }
    let mut neighbours = (0..edges.len())
        .map(|_| Vec::new())
        .collect::<Vec<Vec<Neighbour>>>();
    for a in 0..edges.len() {
        for &b in candidates[a].iter().filter(|b| **b > a) {
            let ab = overlap_ranges(&edges[a].base, &edges[b].base);
            let ba = overlap_ranges(&edges[b].base, &edges[a].base);
            if !ab.is_empty() && !ba.is_empty() {
                neighbours[a].push(Neighbour {
                    index: b,
                    ranges: ab,
                });
                neighbours[b].push(Neighbour {
                    index: a,
                    ranges: ba,
                });
            }
        }
    }
    let mut layout = Layout::default();
    for (index, edge) in edges.iter().enumerate() {
        let path = if neighbours[index].is_empty() {
            TrackPath::between(edge.control[0], edge.control[2])
        } else if neighbours[index]
            .iter()
            .all(|other| edge.same_connection(&edges[other.index]))
        {
            let peers = neighbours[index]
                .iter()
                .map(|other| edges[other.index].line)
                .chain([edge.line])
                .collect::<BTreeSet<_>>();
            let rank = peers.iter().position(|line| *line == edge.line).unwrap();
            edge.base
                .parallel((rank as f32 - (peers.len() - 1) as f32 * 0.5) * LANE_SPACING)
        } else {
            partial_path(index, &edges, &neighbours[index])
        };
        layout
            .paths
            .insert(key(edge.line, edge.from, edge.to), (edge.from, path));
    }
    layout
}
fn partial_path(index: usize, edges: &[Edge], neighbours: &[Neighbour]) -> TrackPath {
    let edge = &edges[index];
    let samples = edge.base.sample_distances(6.);
    let offsets = samples
        .iter()
        .map(|distance| {
            let point = edge.base.sample(*distance).0;
            let mut peers = BTreeMap::from([(edge.line, (index, *distance, 0.))]);
            for neighbour in neighbours {
                if !neighbour
                    .ranges
                    .iter()
                    .any(|(a, b)| *distance >= *a - 0.001 && *distance <= *b + 0.001)
                {
                    continue;
                }
                let other = &edges[neighbour.index];
                let (arc, error) = other.base.project(point);
                let entry = peers
                    .entry(other.line)
                    .or_insert((neighbour.index, arc, error));
                if error < entry.2 {
                    *entry = (neighbour.index, arc, error);
                }
            }
            let rank = peers.keys().position(|line| *line == edge.line).unwrap();
            let (_, (reference, arc, _)) = peers.first_key_value().unwrap();
            edges[*reference].base.tangent(*arc).perp()
                * ((rank as f32 - (peers.len() - 1) as f32 * 0.5) * LANE_SPACING)
        })
        .collect::<Vec<_>>();
    let fan = 48.0_f32.min(edge.base.length * 0.4);
    TrackPath::from_points(
        samples
            .iter()
            .map(|distance| {
                let mut total = Vec2::ZERO;
                let mut weight = 0.;
                for (other, offset) in samples.iter().zip(&offsets) {
                    let w = (1. - (other - distance).abs() / 24.).max(0.);
                    total += *offset * w;
                    weight += w;
                }
                let t = (distance.min(edge.base.length - distance) / fan).clamp(0., 1.);
                edge.base.sample(*distance).0 + total / weight.max(0.001) * (t * t * (3. - 2. * t))
            })
            .collect(),
    )
}

#[cfg(test)]
#[path = "corridors_tests.rs"]
mod tests;

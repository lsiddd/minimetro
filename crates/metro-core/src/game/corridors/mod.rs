//! Geometric corridor discovery and memoized lane geometry, including partial overlaps.
mod lane_cache;
use crate::game::{
    geometry::{TrackPath, route_points},
    network::Network,
    tracks::LANE_SPACING,
};
use bevy::prelude::*;
use std::{
    borrow::Cow,
    cell::OnceCell,
    collections::{BTreeSet, HashMap, VecDeque},
    sync::{Arc, OnceLock},
};
type EdgeKey = (usize, Entity, Entity);
const LAYOUT_CACHE_CAPACITY: usize = 8;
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
impl Signature {
    fn matches(&self, network: &Network, position: &impl Fn(Entity) -> Option<Vec2>) -> bool {
        self.unlocked == network.unlocked
            && self.lines.len() == network.lines.len()
            && self.lines.iter().zip(&network.lines).all(|(stored, line)| {
                stored.closed == line.closed
                    && stored.stops.len() == line.stops.len()
                    && stored.stops.iter().zip(&line.stops).all(|(stop, entity)| {
                        stop.entity == *entity
                            && stop.position
                                == position(*entity)
                                    .filter(|point| point.is_finite())
                                    .map(|point| (point.x.to_bits(), point.y.to_bits()))
                    })
            })
    }
}
#[derive(Default)]
pub(crate) struct LayoutMemo {
    entries: VecDeque<Arc<MemoEntry>>,
}
struct MemoEntry {
    signature: Signature,
    layout: Arc<Layout>,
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
    paths: bevy::platform::collections::HashMap<EdgeKey, CachedPath>,
}
struct CachedPath {
    origin: Entity,
    path: Arc<Directions>,
}

struct Directions {
    forward: TrackPath,
    reverse: OnceLock<TrackPath>,
    reverse_length: f32,
}

impl Directions {
    fn new(forward: TrackPath) -> Arc<Self> {
        // Preserve the accumulation order of TrackPath::reversed without
        // forcing cost-only callers to allocate the reverse polyline.
        let reverse_length = forward
            .points()
            .windows(2)
            .rev()
            .fold(0., |length, pair| length + pair[1].distance(pair[0]));
        Arc::new(Self {
            forward,
            reverse: OnceLock::new(),
            reverse_length,
        })
    }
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
    if !position(from)?.is_finite() || !position(to)?.is_finite() {
        return None;
    }
    TrackLayout::new(network, position).path_for(line, from, to)
}

/// An immutable layout resolved once for a batch of geometry queries. The position
/// source must describe the same snapshot for the lifetime of this handle.
pub(crate) struct TrackLayout<P> {
    layout: Arc<Layout>,
    position: P,
}

/// A proposed edit is consumed once and must not evict the displayed layout from
/// the shared network cache while the other edits are being validated.
pub(crate) fn preview_layout(
    network: &Network,
    positions: &HashMap<Entity, Vec2>,
) -> TrackLayout<impl Fn(Entity) -> Option<Vec2>> {
    TrackLayout {
        layout: Arc::new(build(network, positions)),
        position: move |id| positions.get(&id).copied(),
    }
}

impl<P: Fn(Entity) -> Option<Vec2>> TrackLayout<P> {
    pub fn new(network: &Network, position: P) -> Self {
        // Copy at most eight shared handles onto the stack. Coordinate lookups
        // and content validation run outside the lock, as does geometry building.
        let entries = {
            let cache = network
                .track_cache
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            let mut entries: [Option<Arc<MemoEntry>>; LAYOUT_CACHE_CAPACITY] =
                std::array::from_fn(|_| None);
            for (slot, entry) in entries.iter_mut().zip(cache.entries.iter().rev()) {
                *slot = Some(Arc::clone(entry));
            }
            entries
        };
        let cached = entries
            .into_iter()
            .flatten()
            .find(|entry| entry.signature.matches(network, &position))
            .unwrap_or_else(|| resolve_layout(network, &position));
        Self {
            layout: Arc::clone(&cached.layout),
            position,
        }
    }

    fn endpoints(&self, from: Entity, to: Entity) -> Option<(Vec2, Vec2)> {
        let (start, end) = ((self.position)(from)?, (self.position)(to)?);
        (start.is_finite() && end.is_finite()).then_some((start, end))
    }

    pub fn path_for(&self, line: usize, from: Entity, to: Entity) -> Option<TrackPath> {
        self.curve(line, from, to).map(Cow::into_owned)
    }

    pub fn curve(&self, line: usize, from: Entity, to: Entity) -> Option<Cow<'_, TrackPath>> {
        let (start, end) = self.endpoints(from, to)?;
        Some(match self.layout.paths.get(&key(line, from, to)) {
            Some(cached) if cached.origin == from => Cow::Borrowed(&cached.path.forward),
            Some(cached) => Cow::Borrowed(
                cached
                    .path
                    .reverse
                    .get_or_init(|| cached.path.forward.reversed()),
            ),
            None => Cow::Owned(TrackPath::between(start, end)),
        })
    }

    /// Cost-only consumers do not need to allocate or copy a sampled curve.
    pub fn length_for(&self, line: usize, from: Entity, to: Entity) -> Option<f32> {
        let (start, end) = self.endpoints(from, to)?;
        Some(match self.layout.paths.get(&key(line, from, to)) {
            Some(cached) if cached.origin == from => cached.path.forward.length(),
            Some(cached) => cached.path.reverse_length,
            None => TrackPath::between(start, end).length(),
        })
    }
}

fn resolve_layout(network: &Network, position: &impl Fn(Entity) -> Option<Vec2>) -> Arc<MemoEntry> {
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
    // Building corridor geometry is expensive; publish it only after releasing
    // the memo's lock. Cloned preview networks share this bounded cache.
    let cached = Arc::new(MemoEntry {
        signature,
        layout: Arc::new(build(network, &positions)),
    });
    let mut cache = network
        .track_cache
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    cache.entries.push_back(Arc::clone(&cached));
    while cache.entries.len() > LAYOUT_CACHE_CAPACITY {
        cache.entries.pop_front();
    }
    cached
}
struct Edge {
    line: usize,
    from: Entity,
    to: Entity,
    control: [Vec2; 3],
    base: OnceCell<TrackPath>,
    radius: f32,
}
impl Edge {
    fn base(&self) -> &TrackPath {
        self.base
            .get_or_init(|| TrackPath::rounded(self.control[0], self.control[2], self.radius))
    }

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
    let mut record = |distance, (other, error)| {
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
    };
    let samples = a.sample_distances(6.);
    let (groups, tail) = samples.as_chunks::<4>();
    for distances in groups {
        let points = distances.map(|d| a.position_at(d));
        for (&d, projected) in distances.iter().zip(b.project_four(points)) {
            record(d, projected);
        }
    }
    for &d in tail {
        record(d, b.project(a.position_at(d)));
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
        for (a_id, b_id) in route.connections() {
            if !seen.insert(key(line, a_id, b_id)) {
                continue;
            }
            let (Some(a), Some(b)) = (positions.get(&a_id), positions.get(&b_id)) else {
                continue;
            };
            if !a.is_finite() || !b.is_finite() {
                continue;
            }
            let reverse =
                a.x.total_cmp(&b.x)
                    .then(a.y.total_cmp(&b.y))
                    .then(a_id.to_bits().cmp(&b_id.to_bits()))
                    .is_gt();
            let (from, to, start, end) = if reverse {
                (b_id, a_id, *b, *a)
            } else {
                (a_id, b_id, *a, *b)
            };
            edges.push(Edge {
                line,
                from,
                to,
                control: route_points(start, end),
                base: OnceCell::new(),
                radius: 16.,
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
        if neighbours.is_empty() {
            continue;
        }
        let lines = neighbours
            .iter()
            .map(|other| edges[*other].line)
            .chain([edges[index].line])
            .collect::<BTreeSet<_>>();
        let edge = &mut edges[index];
        edge.radius = 16. + (lines.len() - 1) as f32 * 0.5 * LANE_SPACING;
    }
    let lanes: Vec<_> = candidates
        .iter()
        .enumerate()
        .map(|(i, peers)| lane_cache::Lane::lookup(&edges, i, peers))
        .collect();
    let mut neighbours = (0..edges.len())
        .map(|_| Vec::new())
        .collect::<Vec<Vec<Neighbour>>>();
    for a in 0..edges.len() {
        for &b in candidates[a].iter().filter(|b| **b > a) {
            if lanes[a].path.is_some() && lanes[b].path.is_some() {
                continue;
            }
            let ab = lane_cache::overlaps(&edges[a], &edges[b]);
            if ab.is_empty() {
                continue;
            }
            let ba = lane_cache::overlaps(&edges[b], &edges[a]);
            if !ba.is_empty() {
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
    let mut layout = Layout {
        paths: bevy::platform::collections::HashMap::with_capacity(edges.len()),
    };
    for (index, (edge, mut lane)) in edges.iter().zip(lanes).enumerate() {
        let path = if let Some(path) = lane.path.take() {
            path
        } else if neighbours[index].is_empty() {
            lane_cache::unshared(edge)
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
            Directions::new(
                edge.base()
                    .parallel((rank as f32 - (peers.len() - 1) as f32 * 0.5) * LANE_SPACING),
            )
        } else {
            Directions::new(partial_path(index, &edges, &neighbours[index]))
        };
        lane.store(&path);
        layout.paths.insert(
            key(edge.line, edge.from, edge.to),
            CachedPath {
                origin: edge.from,
                path,
            },
        );
    }
    layout
}
fn partial_path(index: usize, edges: &[Edge], neighbours: &[Neighbour]) -> TrackPath {
    let edge = &edges[index];
    let base = edge.base();
    let samples = base.sample_distances(6.);
    let points: Vec<_> = samples.iter().map(|d| base.position_at(*d)).collect();
    let offsets = samples
        .iter()
        .zip(&points)
        .map(|(distance, point)| {
            let own_bit = 1_u32 << edge.line;
            let mut peers = own_bit;
            let (mut reference, mut arc, mut error) = (edge, *distance, 0.);
            for neighbour in neighbours {
                if !neighbour
                    .ranges
                    .iter()
                    .any(|(a, b)| *distance >= *a - 0.001 && *distance <= *b + 0.001)
                {
                    continue;
                }
                let other = &edges[neighbour.index];
                peers |= 1 << other.line;
                if other.line <= reference.line {
                    let (at, deviation) = other.base().project(*point);
                    if other.line < reference.line || deviation < error {
                        (reference, arc, error) = (other, at, deviation);
                    }
                }
            }
            let rank = (peers & (own_bit - 1)).count_ones();
            reference.base().tangent(arc).perp()
                * ((rank as f32 - (peers.count_ones() - 1) as f32 * 0.5) * LANE_SPACING)
        })
        .collect::<Vec<_>>();
    let fan = 48.0_f32.min(base.length() * 0.4);
    let (mut lo, mut hi) = (0, 0);
    TrackPath::from_points(
        samples
            .iter()
            .zip(points)
            .map(|(distance, point)| {
                while distance - samples[lo] >= 24. {
                    lo += 1;
                }
                while hi < samples.len() && samples[hi] - distance < 24. {
                    hi += 1;
                }
                let mut total = Vec2::ZERO;
                let mut weight = 0.;
                for (other, offset) in samples[lo..hi].iter().zip(&offsets[lo..hi]) {
                    let w = (1. - (other - distance).abs() / 24.).max(0.);
                    total += *offset * w;
                    weight += w;
                }
                let t = (distance.min(base.length() - distance) / fan).clamp(0., 1.);
                point + total / weight.max(0.001) * (t * t * (3. - 2. * t))
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests;

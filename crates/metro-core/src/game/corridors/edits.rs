use super::{Directions, Edge, EdgeKey, key, lane_radius, potential, resolve_lane};
use crate::game::{
    geometry::TrackPath,
    network::{Line, Network},
    tracks::paths_cross,
};
use bevy::{platform::collections::HashMap, prelude::*};
use std::{cell::RefCell, sync::Arc};

thread_local! {
    static INTERSECTIONS: RefCell<HashMap<[u64; 2], bool>> = RefCell::default();
}

#[derive(Clone, Copy)]
struct Leg {
    index: usize,
    reverse: bool,
}

#[derive(Default)]
struct Lane {
    base_peers: Vec<usize>,
    peers: Vec<usize>,
    shape: Vec<(usize, u32)>,
    path: Option<Arc<Directions>>,
    water: [Option<bool>; 2],
}

impl Lane {
    fn crosses(&self, reverse: bool, other: &Self, other_reverse: bool) -> bool {
        // A resolved curve is immutable. Preserve direction and operand order:
        // reversing either can change the endpoint rounding of the intersection.
        let id = |lane: &Self, rev: bool| lane.path.as_ref().unwrap().id | u64::from(rev);
        let pair = [id(self, reverse), id(other, other_reverse)];
        INTERSECTIONS.with_borrow_mut(|cache| {
            if cache.len() >= 32768 {
                cache.clear();
            }
            *cache
                .entry(pair)
                .or_insert_with(|| paths_cross(self.curve(reverse), other.curve(other_reverse)))
        })
    }
    fn curve(&self, reverse: bool) -> &TrackPath {
        let path = self.path.as_ref().unwrap();
        if reverse {
            path.reverse.get_or_init(|| path.forward.reversed())
        } else {
            &path.forward
        }
    }
}

/// Independent replacements of one line in the same displayed network.
pub struct RouteEdits<F> {
    positions: std::collections::HashMap<Entity, Vec2>,
    water: F,
    indices: HashMap<EdgeKey, usize>,
    edges: Vec<Edge>,
    lanes: Vec<Lane>,
    base: Vec<Leg>,
    active: Vec<Leg>,
}

impl<F: FnMut(&TrackPath) -> bool> RouteEdits<F> {
    pub fn new(
        network: &Network,
        positions: &std::collections::HashMap<Entity, Vec2>,
        water: F,
    ) -> Option<Self> {
        let mut batch = Self {
            positions: positions.clone(),
            water,
            indices: HashMap::default(),
            edges: Vec::new(),
            lanes: Vec::new(),
            base: Vec::new(),
            active: Vec::new(),
        };
        for (index, line) in network.lines.iter().enumerate() {
            for (a, b) in line.connections() {
                if index >= network.unlocked || batch.indices.contains_key(&key(index, a, b)) {
                    return None;
                }
                let leg = batch.leg(index, a, b)?;
                let (prior, added) = batch.lanes.split_at_mut(leg.index);
                for &i in &added[0].base_peers {
                    prior[i].base_peers.push(leg.index);
                }
                batch.base.push(leg);
            }
        }
        Some(batch)
    }

    fn leg(&mut self, line: usize, a: Entity, b: Entity) -> Option<Leg> {
        let k = key(line, a, b);
        let index = if let Some(&i) = self.indices.get(&k) {
            i
        } else {
            let edge = Edge::new(
                line,
                a,
                b,
                *self.positions.get(&a)?,
                *self.positions.get(&b)?,
            );
            let mut lane = Lane::default();
            for leg in &self.base {
                let other = &self.edges[leg.index];
                let overlaps = match line.cmp(&other.line) {
                    std::cmp::Ordering::Less => potential(&edge, other),
                    std::cmp::Ordering::Greater => potential(other, &edge),
                    std::cmp::Ordering::Equal => false,
                };
                if overlaps {
                    lane.base_peers.push(leg.index);
                }
            }
            let i = self.edges.len();
            self.indices.insert(k, i);
            self.edges.push(edge);
            self.lanes.push(lane);
            i
        };
        Some(Leg {
            index,
            reverse: self.edges[index].from != a,
        })
    }

    fn resolve(&mut self, i: usize) {
        let lane = &mut self.lanes[i];
        let shape = lane
            .peers
            .iter()
            .map(|&j| (j, self.edges[j].radius.to_bits()));
        if lane.path.is_some() && lane.shape.iter().copied().eq(shape.clone()) {
            return;
        }
        lane.shape.clear();
        lane.shape.extend(shape);
        lane.path = Some(resolve_lane(i, &self.edges, &lane.peers));
        lane.water = [None; 2];
    }

    /// The caller validates the replacement topology (including unique stops).
    pub fn tunnel_count(&mut self, index: usize, replacement: &Line) -> Option<usize> {
        self.active.clear();
        let start = self
            .base
            .partition_point(|leg| self.edges[leg.index].line < index);
        let end = self
            .base
            .partition_point(|leg| self.edges[leg.index].line <= index);
        self.active.extend_from_slice(&self.base[..start]);
        for (a, b) in replacement.connections() {
            let leg = self.leg(index, a, b)?;
            self.active.push(leg);
        }
        let next = self.active.len();
        self.active.extend_from_slice(&self.base[end..]);

        // Only edges of the replaced line can be new. Keep peers in network
        // order, including ties between multiple overlaps on one line.
        for leg in &self.active {
            self.lanes[leg.index].peers.clear();
        }
        for leg in &self.active {
            let i = leg.index;
            let changed = self.edges[i].line == index;
            for k in 0..self.lanes[i].base_peers.len() {
                let j = self.lanes[i].base_peers[k];
                if self.edges[j].line != index {
                    self.lanes[j].peers.push(i);
                }
                if changed {
                    self.lanes[i].peers.push(j);
                }
            }
        }
        self.refresh_radii();
        for pos in start..next {
            let left = self.active[pos];
            self.resolve(left.index);
            let a = &self.edges[left.index];
            let l = &self.lanes[left.index];
            for right in &self.active[start..pos] {
                let b = &self.edges[right.index];
                if a.from == b.from || a.from == b.to || a.to == b.from || a.to == b.to {
                    continue;
                }
                let r = &self.lanes[right.index];
                if r.crosses(right.reverse, l, left.reverse) {
                    return None;
                }
            }
        }
        Some(self.count_water(start, next))
    }

    pub fn displayed_tunnel_count(&mut self) -> usize {
        self.active.clone_from(&self.base);
        for leg in &self.active {
            let lane = &mut self.lanes[leg.index];
            lane.peers.clone_from(&lane.base_peers);
        }
        self.refresh_radii();
        self.count_water(0, 0)
    }

    fn refresh_radii(&mut self) {
        for leg in &self.active {
            let i = leg.index;
            let radius = lane_radius(&self.edges, &self.lanes[i].peers);
            if self.edges[i].radius != radius {
                self.edges[i].radius = radius;
                self.edges[i].base.take();
            }
        }
    }

    fn count_water(&mut self, start: usize, next: usize) -> usize {
        let mut total = 0;
        for pos in 0..self.active.len() {
            let leg = self.active[pos];
            if pos < start || pos >= next {
                self.resolve(leg.index);
            }
            let lane = &mut self.lanes[leg.index];
            let dir = usize::from(leg.reverse);
            let wet = match lane.water[dir] {
                Some(wet) => wet,
                None => {
                    let wet = (self.water)(lane.curve(leg.reverse));
                    lane.water[dir] = Some(wet);
                    wet
                }
            };
            total += usize::from(wet);
        }
        total
    }
}

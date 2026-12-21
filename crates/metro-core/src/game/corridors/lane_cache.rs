use super::{Directions, Edge, TrackPath, overlap_ranges};
use bevy::platform::collections::HashMap;
use std::{cell::RefCell, sync::Arc};

#[derive(Hash, PartialEq, Eq)]
struct Curve {
    start: [u32; 2],
    end: [u32; 2],
    radius: u32,
}

impl From<&Edge> for Curve {
    fn from(edge: &Edge) -> Self {
        Self {
            start: edge.control[0].to_array().map(f32::to_bits),
            end: edge.control[2].to_array().map(f32::to_bits),
            radius: edge.radius.to_bits(),
        }
    }
}

#[derive(Hash, PartialEq, Eq)]
struct Shape {
    curve: Curve,
    line: usize,
    same_connection: bool,
}

type Overlaps = HashMap<[Curve; 2], Vec<(f32, f32)>>;

thread_local! {
    static PATHS: RefCell<HashMap<Vec<Shape>, Arc<Directions>>> = RefCell::default();
    static SINGLE: RefCell<HashMap<Curve, Arc<Directions>>> = RefCell::default();
    static OVERLAPS: RefCell<Overlaps> = RefCell::default();
}

pub(super) fn unshared(edge: &Edge) -> Arc<Directions> {
    SINGLE.with_borrow_mut(|cache| {
        let key = Curve::from(edge);
        if let Some(path) = cache.get(&key) {
            return Arc::clone(path);
        }
        if cache.len() >= 4096 {
            cache.clear();
        }
        let path = Directions::new(TrackPath::between(edge.control[0], edge.control[2]));
        cache.insert(key, Arc::clone(&path));
        path
    })
}

pub(super) fn overlaps(a: &Edge, b: &Edge) -> Vec<(f32, f32)> {
    OVERLAPS.with_borrow_mut(|cache| {
        let key = [Curve::from(a), Curve::from(b)];
        if let Some(ranges) = cache.get(&key) {
            return ranges.clone();
        }
        let ranges = overlap_ranges(a.base(), b.base());
        if ranges.len() <= 32 {
            if cache.len() >= 8192 {
                cache.clear();
            }
            cache.insert(key, ranges.clone());
        }
        ranges
    })
}

#[derive(Default)]
pub(super) struct Lane {
    pub path: Option<Arc<Directions>>,
    key: Vec<Shape>,
}

impl Lane {
    pub fn lookup(edges: &[Edge], index: usize, peers: &[usize]) -> Self {
        if peers.is_empty() || peers.len() > 32 {
            return Self::default();
        }
        let key: Vec<_> = std::iter::once(index)
            .chain(peers.iter().copied())
            .map(|i| {
                let edge = &edges[i];
                Shape {
                    curve: Curve::from(edge),
                    line: edge.line,
                    same_connection: edge.same_connection(&edges[index]),
                }
            })
            .collect();
        PATHS.with_borrow(|cache| match cache.get(&key) {
            Some(path) => Self {
                path: Some(path.clone()),
                key: Vec::new(),
            },
            None => Self { path: None, key },
        })
    }

    pub fn store(self, path: &Arc<Directions>) {
        if !self.key.is_empty() && path.forward.points().len() <= 256 {
            PATHS.with_borrow_mut(|cache| {
                if cache.len() >= 4096 {
                    cache.clear();
                }
                cache.insert(self.key, path.clone());
            });
        }
    }
}

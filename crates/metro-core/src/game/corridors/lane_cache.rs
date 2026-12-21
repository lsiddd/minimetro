use super::{Edge, TrackPath};
use std::{cell::RefCell, collections::HashMap};

#[derive(Hash, PartialEq, Eq)]
struct Shape {
    start: [u32; 2],
    end: [u32; 2],
    radius: u32,
    line: usize,
    same_connection: bool,
}

thread_local! {
    static PATHS: RefCell<HashMap<Vec<Shape>, TrackPath>> = RefCell::default();
}

#[derive(Default)]
pub(super) struct Lane {
    pub path: Option<TrackPath>,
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
                    start: edge.control[0].to_array().map(f32::to_bits),
                    end: edge.control[2].to_array().map(f32::to_bits),
                    radius: edge.radius.to_bits(),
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

    pub fn store(self, path: &TrackPath) {
        if !self.key.is_empty() && path.points().len() <= 256 {
            PATHS.with_borrow_mut(|cache| {
                if cache.len() >= 512 {
                    cache.clear();
                }
                cache.insert(self.key, path.clone());
            });
        }
    }
}

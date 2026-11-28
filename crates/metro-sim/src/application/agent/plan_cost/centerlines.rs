//! Per-observation rounded centerlines for the lightweight public route preview.
use super::{PublicNetwork, crosses_water};
use crate::game::{geometry::TrackPath, maps::CityMap, network::Line, tracks::paths_cross};
use bevy::prelude::Entity;
use std::collections::HashMap;

type Edge = (Entity, Entity);

fn edge(a: Entity, b: Entity) -> Edge {
    if a <= b { (a, b) } else { (b, a) }
}

#[derive(Default)]
pub(super) struct Centerlines {
    paths: HashMap<Edge, (TrackPath, bool)>,
    crossings: HashMap<(Edge, Edge), bool>,
}

impl Centerlines {
    pub fn bound_cache(&mut self) {
        if self.paths.len() >= 8192 {
            self.paths.clear();
        }
    }

    pub fn count(&mut self, line: &Line, view: &PublicNetwork, city: CityMap) -> usize {
        line.connections()
            .filter(|&(a, b)| {
                let (a, b) = edge(a, b);
                let (_, wet) = self.paths.entry((a, b)).or_insert_with(|| {
                    let start = view.positions[&a];
                    let end = view.positions[&b];
                    (
                        TrackPath::between(start, end),
                        crosses_water(city, start, end),
                    )
                });
                *wet
            })
            .count()
    }

    pub fn self_crossing(&mut self, line: &Line) -> bool {
        let edges: Vec<_> = line.connections().map(|(a, b)| edge(a, b)).collect();
        for (i, &ab) in edges.iter().enumerate() {
            for &cd in &edges[i + 1..] {
                if ab.0 == cd.0 || ab.0 == cd.1 || ab.1 == cd.0 || ab.1 == cd.1 {
                    continue;
                }
                let pair = if ab <= cd { (ab, cd) } else { (cd, ab) };
                if self.crossings.len() >= 16384 {
                    self.crossings.clear();
                }
                if *self
                    .crossings
                    .entry(pair)
                    .or_insert_with(|| paths_cross(&self.paths[&pair.0].0, &self.paths[&pair.1].0))
                {
                    return true;
                }
            }
        }
        false
    }
}

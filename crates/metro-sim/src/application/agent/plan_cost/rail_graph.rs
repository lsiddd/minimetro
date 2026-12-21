use super::{CityMap, Network, TrackPath, path_crosses_water, path_for};
use crate::game::{motion::TrainMotion, network::MAX_LINES};
use bevy::prelude::*;
use std::collections::VecDeque;

pub type Route = (Vec<Option<usize>>, bool, bool);
pub type Leg = (usize, usize, usize, f32, f32, bool);
pub type RailGraph = (Vec<Vec<[f32; 4]>>, Vec<Leg>);

pub fn london_tracks(points: Vec<[f32; 2]>, routes: Vec<Route>) -> Result<RailGraph, &'static str> {
    let n = points.len();
    if n > 512 || routes.len() > MAX_LINES || points.iter().flatten().any(|v| !v.is_finite()) {
        return Err("invalid visible London network");
    }
    let positions: Vec<_> = points.into_iter().map(Vec2::from_array).collect();
    let mut network = Network::default();
    network.unlocked = routes.len();
    let mut hidden = n;
    for (line, (stops, closed, _)) in network.lines.iter_mut().zip(&routes) {
        if stops.iter().flatten().any(|i| *i >= n) {
            return Err("station index outside public map");
        }
        line.closed = *closed;
        line.stops = stops
            .iter()
            .map(|stop| {
                let i = stop.unwrap_or_else(|| {
                    hidden += 1;
                    hidden
                });
                Entity::from_bits(i as u64 + 1)
            })
            .collect();
    }
    let regular = TrainMotion::default();
    let express = TrainMotion {
        shinkansen: Some(true),
        ..default()
    };
    let mut legs = Vec::new();
    let mut links = vec![Vec::new(); n];
    let index = |e: Entity| e.to_bits() as usize - 1;
    for (line, route) in network.lines.iter().enumerate() {
        for (a, b) in route.connections() {
            let Some(path) = path_for(&network, line, a, b, |id| positions.get(index(id)).copied())
            else {
                continue;
            };
            let seconds = regular.approach_seconds(path.length());
            let fast = express.approach_seconds(path.length());
            let tunnel = path_crosses_water(CityMap::London, &path);
            let (i, j) = (index(a), index(b));
            legs.push((line, i, j, seconds, fast, tunnel));
            if routes[line].2 {
                links[i].push((j, line, seconds));
                links[j].push((i, line, seconds));
            }
        }
    }
    let matrix = positions
        .iter()
        .enumerate()
        .map(|(i, &start)| {
            let mut best = vec![[(f32::INFINITY, usize::MAX); MAX_LINES]; n];
            let mut queue = VecDeque::from([(i, None, 0.0_f32, 0_usize)]);
            while let Some((at, previous, elapsed, changes)) = queue.pop_front() {
                for &(to, line, duration) in &links[at] {
                    let cost = (
                        elapsed + duration,
                        changes + usize::from(previous.is_some_and(|old| old != line)),
                    );
                    if cost < best[to][line] {
                        best[to][line] = cost;
                        queue.push_back((to, Some(line), cost.0, cost.1));
                    }
                }
            }
            positions
                .iter()
                .enumerate()
                .map(|(j, &end)| {
                    if i == j {
                        return [0.; 4];
                    }
                    let direct = TrackPath::between(start, end);
                    let (seconds, changes) = best[j]
                        .iter()
                        .copied()
                        .reduce(|a, b| if a < b { a } else { b })
                        .unwrap();
                    let tunnel = path_crosses_water(CityMap::London, &direct);
                    let (time, transfers) = if seconds.is_finite() {
                        (seconds, changes as f32)
                    } else {
                        (-1., -1.)
                    };
                    [
                        regular.approach_seconds(direct.length()),
                        f32::from(tunnel),
                        time,
                        transfers,
                    ]
                })
                .collect()
        })
        .collect();
    Ok((matrix, legs))
}

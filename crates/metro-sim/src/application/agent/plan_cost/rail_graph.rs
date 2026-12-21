use super::{CityMap, Network, TrackPath, path_crosses_water, public_tunnel_query};
use crate::game::{motion::TrainMotion, network::MAX_LINES, tracks::TrackLayout};
use bevy::{platform::collections::HashMap, prelude::*};
use std::{
    cell::RefCell,
    collections::VecDeque,
    sync::{Arc, Mutex},
};

pub type Route = (Vec<Option<usize>>, bool, bool);
pub type Leg = (usize, usize, usize, f32, f32, bool);
pub type RailGraph = (Vec<Vec<[f32; 4]>>, Vec<Leg>);

type DirectTracks = Arc<[[f32; 2]]>;
type DirectCache = VecDeque<(Vec<[u32; 2]>, DirectTracks)>;
type SegmentCache = HashMap<[[u32; 2]; 2], [f32; 2]>;

// Paused edits change routes without moving stations. Cache the exact directed
// matrix for each layout instead of locking the shared path cache for every pair.
fn direct_tracks(positions: &[Vec2]) -> DirectTracks {
    static CACHE: Mutex<DirectCache> = Mutex::new(VecDeque::new());
    let key: Vec<_> = positions
        .iter()
        .map(|p| [p.x.to_bits(), p.y.to_bits()])
        .collect();
    {
        let entries = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, tracks)) = entries.iter().find(|(points, _)| points == &key) {
            return Arc::clone(tracks);
        }
    }
    let regular = TrainMotion::default();
    let query = public_tunnel_query(CityMap::London);
    let mut tracks = Vec::with_capacity(positions.len().pow(2));
    // Sibling rollouts can add different stations to the same visible map.
    // Reuse only exact directed pairs, including the order of rounded corners.
    thread_local! { static SEGMENTS: RefCell<SegmentCache> = RefCell::default(); }
    SEGMENTS.with_borrow_mut(|segments| {
        for (i, &start) in positions.iter().enumerate() {
            for (j, &end) in positions.iter().enumerate() {
                if i == j {
                    tracks.push([0.; 2]);
                    continue;
                }
                if segments.len() >= 4096 {
                    segments.clear();
                }
                let track = segments.entry([key[i], key[j]]).or_insert_with(|| {
                    let path = TrackPath::between(start, end);
                    [
                        regular.approach_seconds(path.length()),
                        f32::from(query.needs_tunnel(&path)),
                    ]
                });
                tracks.push(*track);
            }
        }
    });
    let tracks = DirectTracks::from(tracks);
    if positions.len() <= 64 {
        let mut entries = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        entries.truncate(31);
        entries.push_front((key, Arc::clone(&tracks)));
    }
    tracks
}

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
    let layout = TrackLayout::new(&network, |id| positions.get(index(id)).copied());
    for (line, route) in network.lines.iter().enumerate() {
        for (a, b) in route.connections() {
            let Some(path) = layout.curve(line, a, b) else {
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
    let direct = direct_tracks(&positions);
    let unreachable = (f32::INFINITY, usize::MAX);
    let mut best = vec![[unreachable; MAX_LINES]; n];
    let mut queue = VecDeque::with_capacity(n);
    let matrix = (0..n)
        .map(|i| {
            best.as_flattened_mut().fill(unreachable);
            queue.push_back((i, None, 0.0_f32, 0_usize));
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
            (0..n)
                .map(|j| {
                    if i == j {
                        return [0.; 4];
                    }
                    let (seconds, changes) = best[j]
                        .iter()
                        .copied()
                        .reduce(|a, b| if a < b { a } else { b })
                        .unwrap();
                    let (time, transfers) = if seconds.is_finite() {
                        (seconds, changes as f32)
                    } else {
                        (-1., -1.)
                    };
                    let [duration, tunnel] = direct[i * n + j];
                    [duration, tunnel, time, transfers]
                })
                .collect()
        })
        .collect();
    Ok((matrix, legs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_matrix_follows_exact_ordered_positions_across_route_edits() {
        let a = Vec2::new(-298.125, -120.84);
        let b = Vec2::new(264.75, 116.125);
        let c = Vec2::new(-52., 65.);
        let regular = TrainMotion::default();
        for layout in [[a, b, c], [a, c, b], [a + Vec2::X * 0.01, b, c], [a, b, c]] {
            let points = layout.map(|p| p.to_array()).to_vec();
            let route = (vec![Some(0), Some(1), Some(2)], false, true);
            let (open, _) = london_tracks(points.clone(), vec![route]).unwrap();
            let (empty, _) = london_tracks(points, vec![]).unwrap();
            assert!(open[0][2][2] > 0. && empty[0][2][2] < 0.);
            for (i, &start) in layout.iter().enumerate() {
                for (j, &end) in layout.iter().enumerate() {
                    if i != j {
                        let track = TrackPath::between(start, end);
                        let expected = [
                            regular.approach_seconds(track.length()),
                            f32::from(path_crosses_water(CityMap::London, &track)),
                        ];
                        assert_eq!(open[i][j][..2], expected);
                        assert_eq!(empty[i][j][..2], expected);
                    }
                }
            }
        }
    }
}

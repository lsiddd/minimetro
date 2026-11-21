//! Visible and pickable open-line handles, outside the train's station-to-station path.
use crate::game::{network::Network, tracks::path_for};
use bevy::prelude::*;
pub const STEM: f32 = 28.;
pub const HALF_BAR: f32 = 8.5;
#[derive(Clone, Copy, Debug)]
pub struct Terminal {
    pub line: usize,
    pub station: Entity,
    pub center: Vec2,
    pub tip: Vec2,
    pub across: Vec2,
}
pub fn handles(network: &Network, position: impl Fn(Entity) -> Option<Vec2>) -> Vec<Terminal> {
    let mut terminals = Vec::new();
    for (index, line) in network.lines.iter().enumerate().take(network.unlocked) {
        if line.closed || line.stops.len() < 2 {
            continue;
        }
        let last = line.stops.len() - 1;
        for (station, inner) in [
            (line.stops[0], line.stops[1]),
            (line.stops[last], line.stops[last - 1]),
        ] {
            let Some(path) = path_for(network, index, station, inner, &position) else {
                continue;
            };
            let Some(center) = position(station) else {
                continue;
            };
            let Some(direction) = path
                .points()
                .windows(2)
                .map(|pair| pair[1] - pair[0])
                .find(|delta| delta.length_squared() > 0.0001)
            else {
                continue;
            };
            let direction = -direction.normalize();
            terminals.push(Terminal {
                line: index,
                station,
                center,
                tip: center + direction * STEM,
                across: direction.perp() * HALF_BAR,
            });
        }
    }
    terminals
}
pub fn at(
    network: &Network,
    point: Vec2,
    position: impl Fn(Entity) -> Option<Vec2>,
) -> Option<Terminal> {
    at_with_tolerance(network, point, position, 13.)
}
pub fn at_with_tolerance(
    network: &Network,
    point: Vec2,
    position: impl Fn(Entity) -> Option<Vec2>,
    tolerance: f32,
) -> Option<Terminal> {
    if !point.is_finite() {
        return None;
    }
    handles(network, position)
        .into_iter()
        .filter(|handle| handle.tip.distance(point) <= tolerance)
        .min_by(|a, b| {
            a.tip
                .distance_squared(point)
                .total_cmp(&b.tip.distance_squared(point))
                .then_with(|| (a.line != network.selected).cmp(&(b.line != network.selected)))
        })
}
/// A dragged terminal ends at the pointer, perpendicular to the last preview segment.
pub fn preview(path: &crate::game::geometry::TrackPath) -> Option<(Vec2, Vec2)> {
    let tip = *path.points().last()?;
    let tangent = path
        .points()
        .windows(2)
        .rev()
        .map(|pair| pair[1] - pair[0])
        .find(|delta| delta.length_squared() > 0.0001)?;
    Some((tip, tangent.normalize().perp() * HALF_BAR))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn terminals_follow_both_rounded_end_tangents_and_closed_lines_have_no_handles() {
        let a = Entity::from_bits(1);
        let b = Entity::from_bits(2);
        let mut network = Network::default();
        network.lines[0].stops = vec![a, b];
        let position = |entity| {
            Some(if entity == a {
                Vec2::ZERO
            } else {
                Vec2::new(180., 60.)
            })
        };
        let ends = handles(&network, position);
        assert_eq!(ends.len(), 2);
        for handle in ends {
            assert!((handle.center.distance(handle.tip) - STEM).abs() < 0.001);
            assert!(handle.across.dot(handle.tip - handle.center).abs() < 0.001);
            assert_eq!(
                at(&network, handle.tip, position).unwrap().station,
                handle.station
            );
        }
        network.lines[0].closed = true;
        assert!(handles(&network, position).is_empty());
    }
}

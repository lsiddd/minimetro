//! Shared track geometry for every consumer, including partially overlapping corridors.
pub(crate) use crate::game::corridors::TrackLayout;
use crate::game::{
    geometry::TrackPath,
    network::{Line, Network},
};
use bevy::prelude::*;
pub const LANE_SPACING: f32 = 14.;
pub fn connects(line: &Line, a: Entity, b: Entity) -> bool {
    line.stops
        .windows(2)
        .any(|pair| (pair[0] == a && pair[1] == b) || (pair[0] == b && pair[1] == a))
        || (line.closed
            && ((line.stops.first() == Some(&a) && line.stops.last() == Some(&b))
                || (line.stops.first() == Some(&b) && line.stops.last() == Some(&a))))
}
pub fn path_for(
    network: &Network,
    line: usize,
    from: Entity,
    to: Entity,
    position: impl Fn(Entity) -> Option<Vec2>,
) -> Option<TrackPath> {
    crate::game::corridors::path_for(network, line, from, to, position)
}
/// Validate the actual rounded paths, allowing the common endpoints of adjacent legs.
pub fn valid_route_geometry(
    network: &Network,
    index: usize,
    line: &Line,
    positions: &std::collections::HashMap<Entity, Vec2>,
) -> bool {
    let mut proposed = network.clone();
    let Some(replacement) = proposed.lines.get_mut(index) else {
        return false;
    };
    *replacement = line.clone();
    let layout = TrackLayout::new(&proposed, |id| positions.get(&id).copied());
    valid_line_geometry(&layout, index, line)
}

pub(crate) fn valid_line_geometry(
    layout: &TrackLayout<impl Fn(Entity) -> Option<Vec2>>,
    index: usize,
    line: &Line,
) -> bool {
    let mut paths = Vec::with_capacity(line.stops.len());
    for (a, b) in line.connections() {
        let Some(path) = layout.curve(index, a, b) else {
            return false;
        };
        paths.push((a, b, path));
    }
    for (i, (a, b, left)) in paths.iter().enumerate() {
        for (c, d, right) in paths.iter().skip(i + 1) {
            if a == c || a == d || b == c || b == d {
                continue;
            }
            if paths_cross(left, right) {
                return false;
            }
        }
    }
    true
}

/// Inclusive segment intersection on two rendered polylines. Callers omit
/// comparisons between track legs with a common station.
pub fn paths_cross(left: &TrackPath, right: &TrackPath) -> bool {
    for ab in left.points().windows(2) {
        for cd in right.points().windows(2) {
            let u = ab[1] - ab[0];
            let v = cd[1] - cd[0];
            let denominator = u.perp_dot(v);
            if denominator.abs() < 0.00001 {
                continue;
            }
            let delta = cd[0] - ab[0];
            let t = delta.perp_dot(v) / denominator;
            let q = delta.perp_dot(u) / denominator;
            if (0. ..=1.).contains(&t) && (0. ..=1.).contains(&q) {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn geometry_requires_an_existing_line_and_positions_for_each_stop() {
        let network = Network::default();
        let a = Entity::from_bits(1);
        let b = Entity::from_bits(2);
        let route = Line {
            stops: vec![a, b],
            closed: false,
        };
        let positions = std::collections::HashMap::from([(a, Vec2::ZERO)]);
        assert!(!valid_route_geometry(&network, 0, &route, &positions));
        assert!(!valid_route_geometry(
            &network,
            network.lines.len(),
            &route,
            &positions
        ));
    }
    #[test]
    fn parallel_lanes_stay_separate_reverse_exactly_and_meet_station_centres() {
        let a = Entity::from_bits(1);
        let b = Entity::from_bits(2);
        let mut network = Network::default();
        for route in &mut network.lines[..3] {
            route.stops = vec![a, b];
        }
        let position = |entity| {
            Some(if entity == a {
                Vec2::new(-200., -80.)
            } else {
                Vec2::new(200., 120.)
            })
        };
        let paths = (0..3)
            .map(|line| path_for(&network, line, a, b, position).unwrap())
            .collect::<Vec<_>>();
        for (line, forward) in paths.iter().enumerate() {
            let reverse = path_for(&network, line, b, a, position).unwrap();
            assert_eq!(forward.points().first(), Some(&position(a).unwrap()));
            assert_eq!(forward.points().last(), Some(&position(b).unwrap()));
            for step in 0..=100 {
                let distance = forward.length() * step as f32 / 100.;
                assert!(
                    forward
                        .sample(distance)
                        .0
                        .distance(reverse.sample(reverse.length() - distance).0)
                        < 0.002
                );
            }
        }
        for pair in paths.windows(2) {
            assert!(
                pair[0]
                    .sample(pair[0].length() * 0.5)
                    .0
                    .distance(pair[1].sample(pair[1].length() * 0.5).0)
                    > 10.
            );
        }
    }
    #[test]
    fn unshared_tracks_keep_their_original_geometry() {
        let a = Entity::from_bits(1);
        let b = Entity::from_bits(2);
        let mut network = Network::default();
        network.lines[0].stops = vec![a, b];
        let position = |entity| {
            Some(if entity == a {
                Vec2::ZERO
            } else {
                Vec2::new(150., 75.)
            })
        };
        assert_eq!(
            path_for(&network, 0, a, b, position).unwrap().points(),
            TrackPath::between(position(a).unwrap(), position(b).unwrap()).points()
        );
    }
    #[test]
    fn seven_lane_bundles_have_finite_paths_without_self_intersections() {
        let a = Entity::from_bits(1);
        let b = Entity::from_bits(2);
        let mut network = Network {
            unlocked: 7,
            ..default()
        };
        for route in &mut network.lines {
            route.stops = vec![a, b];
        }
        for end in [
            Vec2::new(400., 200.),
            Vec2::new(60., 100.),
            Vec2::new(100., 60.),
            Vec2::new(100., -60.),
        ] {
            for line in 0..7 {
                let path = path_for(&network, line, a, b, |entity| {
                    Some(if entity == a { Vec2::ZERO } else { end })
                })
                .unwrap();
                assert!(path.length().is_finite());
                assert!(path.points().iter().all(|point| point.is_finite()));
                for (i, left) in path.points().windows(2).enumerate() {
                    for right in path.points().windows(2).skip(i + 2) {
                        let ab = left[1] - left[0];
                        let cd = right[1] - right[0];
                        let denominator = ab.perp_dot(cd);
                        if denominator.abs() < 0.00001 {
                            continue;
                        }
                        let delta = right[0] - left[0];
                        let t = delta.perp_dot(cd) / denominator;
                        let u = delta.perp_dot(ab) / denominator;
                        assert!(
                            !(0.0001..0.9999).contains(&t) || !(0.0001..0.9999).contains(&u),
                            "Self crossing: line {line}, end {end}, {left:?} / {right:?}"
                        );
                    }
                }
            }
        }
    }
}

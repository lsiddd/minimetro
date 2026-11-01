//! Cached cross-sections for rivers with vertical reaches and bends in any direction.
use bevy::prelude::*;
pub fn sections(knots: &[Vec2], radius: f32, width: f32) -> (Vec<Vec2>, Vec<[Vec2; 2]>) {
    if knots.len() < 2 {
        return (Vec::new(), Vec::new());
    }
    let mut points = vec![knots[0]];
    for triple in knots.windows(3) {
        let incoming = (triple[1] - triple[0]).normalize_or_zero();
        let outgoing = (triple[2] - triple[1]).normalize_or_zero();
        let trim = radius
            .min(triple[1].distance(triple[0]) * 0.4)
            .min(triple[2].distance(triple[1]) * 0.4);
        let entry = triple[1] - incoming * trim;
        let exit = triple[1] + outgoing * trim;
        points.push(entry);
        for step in 1..=12 {
            let t = step as f32 / 12.;
            points.push(entry * (1. - t).powi(2) + triple[1] * (2. * t * (1. - t)) + exit * t * t);
        }
    }
    points.push(*knots.last().unwrap());
    points.dedup_by(|a, b| a.distance_squared(*b) < 0.00001);
    let banks = points
        .iter()
        .enumerate()
        .map(|(index, point)| {
            let before = (*point - points[index.saturating_sub(1)]).normalize_or_zero();
            let after = (points[(index + 1).min(points.len() - 1)] - *point).normalize_or_zero();
            let normal = if before == Vec2::ZERO {
                after.perp()
            } else if after == Vec2::ZERO {
                before.perp()
            } else {
                (before.perp() + after.perp()).normalize_or_zero()
            };
            let reference = if after == Vec2::ZERO {
                before.perp()
            } else {
                after.perp()
            };
            let offset = normal * width / normal.dot(reference).abs().max(0.25);
            [*point - offset, *point + offset]
        })
        .collect();
    (points, banks)
}
pub fn contains(sections: &[[Vec2; 2]], point: Vec2) -> bool {
    fn triangle(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> bool {
        if (b - a).perp_dot(c - a).abs() < 0.00001 {
            return false;
        }
        let sides = [
            (b - a).perp_dot(p - a),
            (c - b).perp_dot(p - b),
            (a - c).perp_dot(p - c),
        ];
        sides.iter().all(|side| *side >= -0.0001) || sides.iter().all(|side| *side <= 0.0001)
    }
    sections.windows(2).any(|pair| {
        triangle(point, pair[0][0], pair[1][0], pair[0][1])
            || triangle(point, pair[0][1], pair[1][0], pair[1][1])
    })
}

/// Preserve both traced bank polylines, including every rounded vertex.
pub fn between_banks(a: &[Vec2], b: &[Vec2], radius: f32) -> (Vec<Vec2>, Vec<[Vec2; 2]>) {
    let a = crate::game::geometry::TrackPath::from_points(sections(a, radius, 0.).0);
    let b = crate::game::geometry::TrackPath::from_points(sections(b, radius, 0.).0);
    let mut fractions = vec![0., 1.];
    for path in [&a, &b] {
        let mut distance = 0.;
        for pair in path.points().windows(2) {
            distance += pair[0].distance(pair[1]);
            fractions.push(distance / path.length());
        }
    }
    fractions.sort_by(f32::total_cmp);
    fractions.dedup_by(|a, b| (*a - *b).abs() < 0.000001);
    let ribbon = fractions
        .into_iter()
        .map(|fraction| {
            [
                a.sample(a.length() * fraction).0,
                b.sample(b.length() * fraction).0,
            ]
        })
        .collect::<Vec<_>>();
    let centers = ribbon
        .iter()
        .map(|pair| (pair[0] + pair[1]) * 0.5)
        .collect();
    (centers, ribbon)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::geometry::TrackPath;
    use crate::game::terrain::River;
    #[test]
    fn independently_traced_banks_keep_their_vertices_and_a_continuous_water_strip() {
        let a = [
            Vec2::new(20., -100.),
            Vec2::new(20., 0.),
            Vec2::new(100., 0.),
        ];
        let b = [
            Vec2::new(-20., -100.),
            Vec2::new(-20., 40.),
            Vec2::new(100., 40.),
        ];
        let (_, ribbon) = between_banks(&a, &b, 8.);
        for (index, bank) in [&a, &b].into_iter().enumerate() {
            for point in sections(bank, 8., 0.).0 {
                let distance = ribbon
                    .windows(2)
                    .map(|pair| {
                        crate::game::islands::bank_distance(point, pair[0][index], pair[1][index])
                    })
                    .fold(f32::INFINITY, f32::min);
                assert!(distance < 0.001, "A traced bank vertex was lost: {point:?}");
            }
        }
        for point in [Vec2::new(0., -50.), Vec2::new(0., 10.), Vec2::new(70., 20.)] {
            assert!(contains(&ribbon, point));
        }
        for point in [Vec2::new(30., -50.), Vec2::new(70., 50.)] {
            assert!(!contains(&ribbon, point));
        }
    }
    #[test]
    fn vertical_reaches_keep_width_and_share_exact_water_and_crossing_geometry() {
        let knots = [
            Vec2::new(-100., 0.),
            Vec2::ZERO,
            Vec2::new(0., 100.),
            Vec2::new(100., 100.),
        ];
        let (centers, ribbon) = sections(&knots, 18., 10.);
        assert!(ribbon.iter().flatten().all(|point| point.is_finite()));
        let river = River {
            centers,
            ribbon,
            half_width: 10.,
            ..default()
        };
        assert!(river.contains(Vec2::new(0., 50.)));
        assert!(!river.contains(Vec2::new(11., 50.)));
        assert!(!river.is_land(Vec2::new(20., 50.), 22.));
        assert!(river.is_land(Vec2::new(40., 50.), 22.));
        assert!(river.intersects(&TrackPath::between(
            Vec2::new(-30., 50.),
            Vec2::new(30., 50.)
        )));
        assert!(!river.intersects(&TrackPath::between(
            Vec2::new(-30., 40.),
            Vec2::new(-30., 60.)
        )));
        for index in 0..river.centers.len() {
            let [a, b] = river.section(index);
            assert!(river.contains((a + b) * 0.5));
            assert!(a.distance(b) >= 19.99);
        }
    }
}

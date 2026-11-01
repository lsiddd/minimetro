//! Hollow rail sections identify stations passed without a connection.
use crate::game::{geometry::TrackPath, stations::STATION_RADIUS};
use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
/// Rendering-only cutout: picking, train movement and routing retain the full path.
pub fn stroke(path: &TrackPath, stations: &[Vec2]) -> Mesh {
    let centers = stations
        .iter()
        .copied()
        .filter(|point| path.project(*point).1 <= STATION_RADIUS + 3.5)
        .collect::<Vec<_>>();
    if centers.is_empty() {
        return crate::presentation::rail_mesh::stroke(path, false);
    }
    let radius = STATION_RADIUS + 18.;
    // Miter offsets meet at the same point on both neighbouring segments.
    let offsets = path
        .points()
        .iter()
        .enumerate()
        .map(|(index, point)| {
            let before = (*point - path.points()[index.saturating_sub(1)]).normalize_or_zero();
            let after = (path.points()[(index + 1).min(path.points().len() - 1)] - *point)
                .normalize_or_zero();
            let reference = if after == Vec2::ZERO {
                before.perp()
            } else {
                after.perp()
            };
            let normal = if before == Vec2::ZERO || after == Vec2::ZERO {
                reference
            } else {
                (before.perp() + after.perp()).normalize_or_zero()
            };
            normal / normal.dot(reference).abs().max(0.25)
        })
        .collect::<Vec<_>>();
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for (index, pair) in path.points().windows(2).enumerate() {
        let delta = pair[1] - pair[0];
        let length_squared = delta.length_squared();
        if length_squared < 0.000001 {
            continue;
        }
        let mut cuts = vec![0., 1.];
        for center in &centers {
            let offset = pair[0] - *center;
            let b = 2. * offset.dot(delta);
            let c = offset.length_squared() - radius * radius;
            let discriminant = b * b - 4. * length_squared * c;
            if discriminant >= 0. {
                for root in [
                    (-b - discriminant.sqrt()) / (2. * length_squared),
                    (-b + discriminant.sqrt()) / (2. * length_squared),
                ] {
                    if root > 0. && root < 1. {
                        cuts.push(root);
                    }
                }
            }
        }
        cuts.sort_by(f32::total_cmp);
        cuts.dedup_by(|a, b| (*a - *b).abs() < 0.00001);
        for interval in cuts.windows(2) {
            let a = pair[0] + delta * interval[0];
            let b = pair[0] + delta * interval[1];
            let normal_a = offsets[index].lerp(offsets[index + 1], interval[0]);
            let normal_b = offsets[index].lerp(offsets[index + 1], interval[1]);
            let hollow = centers
                .iter()
                .any(|center| ((a + b) * 0.5).distance_squared(*center) < radius * radius);
            let bands: &[(f32, f32)] = if hollow {
                &[(-3.5, -1.5), (1.5, 3.5)]
            } else {
                &[(-3.5, 3.5)]
            };
            for &(inner, outer) in bands {
                let first = vertices.len() as u32;
                vertices.extend(
                    [
                        a + normal_a * inner,
                        b + normal_b * inner,
                        a + normal_a * outer,
                        b + normal_b * outer,
                    ]
                    .map(|point| [point.x, point.y, 0.]),
                );
                indices.extend([first, first + 1, first + 2, first + 2, first + 1, first + 3]);
            }
        }
    }
    let count = vertices.len();
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, vertices)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0., 0., 1.]; count])
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, vec![[0., 0.]; count])
    .with_inserted_indices(Indices::U32(indices))
}

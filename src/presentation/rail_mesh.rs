//! One rounded stroke mesh per rail path, independent of polyline sample count.
use crate::game::geometry::TrackPath;
use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
pub fn stroke(path: &TrackPath, dashed: bool) -> Mesh {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut piece = |points: &[Vec2]| {
        for pair in points.windows(2) {
            let normal = (pair[1] - pair[0]).normalize_or_zero().perp() * 3.5;
            let start = vertices.len() as u32;
            vertices.extend(
                [
                    pair[0] - normal,
                    pair[0] + normal,
                    pair[1] - normal,
                    pair[1] + normal,
                ]
                .map(|p| [p.x, p.y, 0.]),
            );
            indices.extend([start, start + 2, start + 1, start + 1, start + 2, start + 3]);
        }
        for point in points {
            let start = vertices.len() as u32;
            vertices.push([point.x, point.y, 0.]);
            for index in 0..12 {
                let angle = index as f32 / 12. * std::f32::consts::TAU;
                let p = *point + Vec2::from_angle(angle) * 3.5;
                vertices.push([p.x, p.y, 0.]);
            }
            for index in 0..12 {
                indices.extend([start, start + 1 + index, start + 1 + (index + 1) % 12]);
            }
        }
    };
    if dashed {
        let mut distance = 0.;
        while distance < path.length() {
            piece(&[
                path.sample(distance).0,
                path.sample((distance + 7.).min(path.length())).0,
            ]);
            distance += 13.;
        }
    } else {
        piece(path.points());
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stroke_meshes_keep_finite_vertices_and_valid_indices_for_curves_and_degenerate_paths() {
        for path in [
            TrackPath::between(Vec2::ZERO, Vec2::new(300., 100.)).parallel(42.),
            TrackPath::between(Vec2::ZERO, Vec2::ZERO),
        ] {
            for dashed in [false, true] {
                let mesh = stroke(&path, dashed);
                assert!(
                    mesh.indices()
                        .unwrap()
                        .iter()
                        .all(|index| index < mesh.count_vertices())
                );
                let Some(bevy::mesh::VertexAttributeValues::Float32x3(positions)) =
                    mesh.attribute(Mesh::ATTRIBUTE_POSITION)
                else {
                    panic!("Missing vertices");
                };
                assert!(
                    positions
                        .iter()
                        .flatten()
                        .all(|coordinate| coordinate.is_finite())
                );
            }
        }
    }
}

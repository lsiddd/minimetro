//! Shared vector glyphs for stations, waiting passengers and train occupancy.
use crate::game::stations::Shape;
use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};

pub fn outline(shape: Shape) -> Vec<Vec2> {
    let regular = |n: usize, r: f32| {
        (0..n)
            .map(|i| {
                Vec2::from_angle(
                    std::f32::consts::FRAC_PI_2 + std::f32::consts::TAU * i as f32 / n as f32,
                ) * r
            })
            .collect()
    };
    match shape {
        Shape::Circle => regular(64, 1.0),
        Shape::Triangle => vec![
            Vec2::new(0.0, 1.15),
            Vec2::new(-1.0, -0.75),
            Vec2::new(1.0, -0.75),
        ],
        Shape::Square => vec![
            Vec2::new(-1.0, -1.0),
            Vec2::new(1.0, -1.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(-1.0, 1.0),
        ],
        Shape::Diamond => vec![
            Vec2::new(0.0, 1.15),
            Vec2::new(-0.9, 0.0),
            Vec2::new(0.0, -1.15),
            Vec2::new(0.9, 0.0),
        ],
        Shape::Pentagon => regular(5, 1.1),
        Shape::Star => (0..10)
            .map(|i| {
                Vec2::from_angle(
                    std::f32::consts::FRAC_PI_2 + std::f32::consts::TAU * i as f32 / 10.0,
                ) * if i % 2 == 0 { 1.15 } else { 0.48 }
            })
            .collect(),
        Shape::Cross => [
            (-0.33, 1.0),
            (-0.33, 0.33),
            (-1.0, 0.33),
            (-1.0, -0.33),
            (-0.33, -0.33),
            (-0.33, -1.0),
            (0.33, -1.0),
            (0.33, -0.33),
            (1.0, -0.33),
            (1.0, 0.33),
            (0.33, 0.33),
            (0.33, 1.0),
        ]
        .map(|(x, y)| Vec2::new(x, y))
        .to_vec(),
        Shape::Egg => (0..64)
            .map(|i| {
                let p = Vec2::from_angle(std::f32::consts::TAU * i as f32 / 64.0);
                Vec2::new(p.x * 0.72, p.y * 1.1)
            })
            .collect(),
        Shape::Gem => [
            (-1.0, 0.4),
            (-0.55, -1.0),
            (0.55, -1.0),
            (1.0, 0.4),
            (0.65, 1.0),
            (-0.65, 1.0),
        ]
        .map(|(x, y)| Vec2::new(x, y))
        .to_vec(),
        Shape::Wedge => {
            let center = Vec2::splat(-0.45);
            let mut p = vec![center];
            p.extend((0..=24).map(|i| {
                center + Vec2::from_angle(std::f32::consts::FRAC_PI_2 * i as f32 / 24.0) * 1.3
            }));
            p
        }
    }
}
fn mesh(positions: Vec<[f32; 3]>, indices: Vec<u32>) -> Mesh {
    let n = positions.len();
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 0.0, 1.0]; n])
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, vec![[0.0, 0.0]; n])
    .with_inserted_indices(Indices::U32(indices))
}
pub fn filled(shape: Shape) -> Mesh {
    let points = outline(shape);
    let mut positions = vec![[0.0, 0.0, 0.0]];
    positions.extend(points.iter().map(|p| [p.x, p.y, 0.0]));
    let indices = (0..points.len())
        .flat_map(|i| [0, (i + 1) as u32, ((i + 1) % points.len() + 1) as u32])
        .collect();
    mesh(positions, indices)
}
pub fn stroked(shape: Shape, radius: f32, width: f32) -> Mesh {
    let points = outline(shape)
        .into_iter()
        .map(|p| p * radius)
        .collect::<Vec<_>>();
    let mut positions = Vec::with_capacity(points.len() * 2);
    let mut indices = Vec::with_capacity(points.len() * 6);
    for index in 0..points.len() {
        let point = points[index];
        let before = (point - points[(index + points.len() - 1) % points.len()])
            .normalize_or_zero()
            .perp();
        let after = (points[(index + 1) % points.len()] - point)
            .normalize_or_zero()
            .perp();
        let miter = (before + after).normalize_or_zero();
        let denominator = miter.dot(after);
        let offset = if denominator.abs() > 0.001 {
            miter * (width * 0.5 / denominator)
        } else {
            after * width * 0.5
        };
        positions.extend([point - offset, point + offset].map(|point| [point.x, point.y, 0.]));
        let a = (index * 2) as u32;
        let b = (((index + 1) % points.len()) * 2) as u32;
        indices.extend([a, b, a + 1, a + 1, b, b + 1]);
    }
    mesh(positions, indices)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_destination_glyphs_have_valid_fill_and_outline_meshes() {
        for shape in Shape::ALL {
            assert!(outline(shape).len() >= 3);
            for mesh in [filled(shape), stroked(shape, 12.5, 3.0)] {
                let count = mesh.count_vertices();
                assert!(count >= 3);
                assert!(mesh.indices().unwrap().iter().all(|i| i < count));
            }
        }
    }
}

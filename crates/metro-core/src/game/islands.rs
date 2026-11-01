//! Convex land islands cut out of the river ribbon.
use bevy::prelude::*;
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Island {
    #[serde(with = "crate::game::serialization::vec2s")]
    pub outline: Vec<Vec2>,
}
impl Island {
    pub fn rounded(self, radius: f32) -> Self {
        let mut outline = Vec::new();
        for index in 0..self.outline.len() {
            let corner = self.outline[index];
            let incoming =
                corner - self.outline[(index + self.outline.len() - 1) % self.outline.len()];
            let outgoing = self.outline[(index + 1) % self.outline.len()] - corner;
            let trim = radius
                .max(0.)
                .min(incoming.length() * 0.3)
                .min(outgoing.length() * 0.3);
            let a = corner - incoming.normalize_or_zero() * trim;
            let b = corner + outgoing.normalize_or_zero() * trim;
            for step in 0..=8 {
                let t = step as f32 / 8.;
                outline.push((1. - t) * (1. - t) * a + 2. * (1. - t) * t * corner + t * t * b);
            }
        }
        Self { outline }
    }

    pub fn banks(&self) -> impl Iterator<Item = (Vec2, Vec2)> + '_ {
        self.outline
            .iter()
            .copied()
            .zip(self.outline.iter().copied().cycle().skip(1))
            .take(self.outline.len())
    }
    pub fn contains(&self, point: Vec2) -> bool {
        if self.outline.len() < 3 {
            return false;
        }
        let mut inside = false;
        for (a, b) in self.banks() {
            if bank_distance(point, a, b) < 0.0001 {
                return true;
            }
            if (a.y > point.y) != (b.y > point.y)
                && point.x < (b.x - a.x) * (point.y - a.y) / (b.y - a.y) + a.x
            {
                inside = !inside;
            }
        }
        inside
    }
}
pub(crate) fn bank_distance(point: Vec2, a: Vec2, b: Vec2) -> f32 {
    let delta = b - a;
    let t = if delta.length_squared() < 0.000001 {
        0.
    } else {
        ((point - a).dot(delta) / delta.length_squared()).clamp(0., 1.)
    };
    point.distance(a + delta * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::geometry::TrackPath;
    use crate::game::maps::CityMap;
    fn paris_point(x: f32, y: f32) -> Vec2 {
        Vec2::new(x - 600., 337.5 - y) * (800. / 675.)
    }
    #[test]
    fn paris_islands_are_land_with_two_water_channels_and_safe_station_centres() {
        let terrain = CityMap::Paris.terrain();
        let river = terrain.river.as_ref().unwrap();
        assert_eq!(river.islands.len(), 2);
        for (x, y, delta) in [(670., 390., 75.), (850., 450., 70.)] {
            let point = paris_point(x, y);
            assert!(!river.contains(point));
            assert!(terrain.is_land(point, 22.));
            assert!(river.contains(paris_point(x, y - delta)));
            assert!(river.contains(paris_point(x, y + delta)));
        }
        assert!(!terrain.is_land(paris_point(670., 350.), 22.));
        assert!(terrain.needs_tunnel(&TrackPath::between(
            paris_point(670., 220.),
            paris_point(670., 390.)
        )));
        assert!(terrain.needs_tunnel(&TrackPath::between(
            paris_point(670., 390.),
            paris_point(670., 560.)
        )));
        assert!(!terrain.needs_tunnel(&TrackPath::between(
            paris_point(620., 390.),
            paris_point(700., 390.)
        )));
    }
    #[test]
    fn river_width_interpolation_matches_rendered_banks_and_island_winding_does_not_change_land() {
        let river = crate::game::terrain::River {
            centers: vec![
                Vec2::new(-100., 0.),
                Vec2::new(0., 20.),
                Vec2::new(100., 0.),
            ],
            widths: vec![10., 20., 10.],
            ..default()
        };
        for pair in river.centers.windows(2) {
            let x = (pair[0].x + pair[1].x) * 0.5;
            let width = (river.width_at(pair[0].x) + river.width_at(pair[1].x)) * 0.5;
            assert!((river.width_at(x) - width).abs() < 0.001);
            let center = river.center_y(x);
            assert!(river.contains(Vec2::new(x, center + width - 0.01)));
            assert!(!river.contains(Vec2::new(x, center + width + 0.01)));
        }
        let mut island = CityMap::Paris.terrain().river.unwrap().islands[0].clone();
        island.outline.reverse();
        assert!(island.contains(paris_point(670., 390.)));
        assert!(!island.contains(paris_point(670., 300.)));
    }
}

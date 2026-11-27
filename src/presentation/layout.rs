//! Viewport-aware control coordinates, shared by drawing and hit tests.
use bevy::prelude::*;
#[derive(Resource, Debug, Clone, Copy, PartialEq)]
pub struct HudLayout {
    pub mobile: bool,
    pub half_size: Vec2,
    pub pixel_scale: f32,
}
impl Default for HudLayout {
    fn default() -> Self {
        Self {
            mobile: false,
            half_size: Vec2::new(640., 400.),
            pixel_scale: 1.,
        }
    }
}
impl HudLayout {
    pub fn from_viewport(size: Vec2) -> Self {
        Self::for_width(size, 1000.)
    }
    fn for_width(size: Vec2, min_width: f32) -> Self {
        let aspect = (size.x / size.y.max(1.)).max(0.1);
        Self {
            mobile: cfg!(any(target_os = "android", target_os = "ios")) || size.x < 720.,
            half_size: size * 0.5,
            pixel_scale: min_width.max(800. * aspect) / size.x.max(1.),
        }
    }
    pub fn palette(self, index: usize, count: usize) -> Vec2 {
        if self.mobile {
            Vec2::new(
                self.half_size.x - 38.,
                (count as f32 - 1.) * 25. - index as f32 * 50.,
            )
        } else {
            Vec2::new(
                40. + (index as f32 - (count as f32 - 1.) * 0.5) * 46.,
                -self.half_size.y + 75.,
            )
        }
    }
    pub fn resource(self, index: usize) -> Vec2 {
        if self.mobile {
            Vec2::new(-self.half_size.x + 38., 100. - index as f32 * 50.)
        } else {
            Vec2::new(
                [-260., -205., -150., 255., 320.][index],
                -self.half_size.y + 75.,
            )
        }
    }
}
pub fn palette_position(index: usize, count: usize) -> Vec2 {
    HudLayout::default().palette(index, count)
}
pub(crate) fn update_layout(
    camera: Single<&Camera, With<super::scene::MapCamera>>,
    mut layout: ResMut<HudLayout>,
    maps: Option<Res<crate::game::maps::MapSelection>>,
) {
    let min_width = crate::game::expansion::projection_min_width(
        maps.map_or(crate::game::maps::CityMap::Procedural, |maps| maps.active),
    );
    let Some(size) = camera
        .logical_viewport_size()
        .filter(|size| size.min_element() > 0.)
    else {
        return;
    };
    let next = HudLayout::for_width(size, min_width);
    if *layout != next {
        *layout = next;
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn phone_and_desktop_have_separate_reachable_control_regions() {
        for size in [
            Vec2::new(640., 360.),
            Vec2::new(390., 844.),
            Vec2::new(1280., 800.),
            Vec2::new(2340., 1080.),
        ] {
            let layout = HudLayout::from_viewport(size);
            for index in 0..7 {
                let p = layout.palette(index, 7);
                assert!(p.x.abs() + 24. <= layout.half_size.x);
                assert!(p.y.abs() + 24. <= layout.half_size.y);
            }
            for index in 0..5 {
                let p = layout.resource(index);
                assert!(p.x.abs() + 24. <= layout.half_size.x);
                assert!(p.y.abs() + 24. <= layout.half_size.y);
            }
        }
    }
}

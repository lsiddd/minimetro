//! Shared city growth bounds and camera expansion curve.
use super::state::DAY_SECONDS;

pub fn projection_min_width(city: super::maps::CityMap) -> f32 {
    if city == super::maps::CityMap::London {
        1664.
    } else {
        1000.
    }
}

/// Unscaled AutoMin projection for a window, shared by the public sensor.
pub fn projection_size(
    size: bevy::prelude::Vec2,
    city: super::maps::CityMap,
) -> bevy::prelude::Vec2 {
    let size = size.max(bevy::prelude::Vec2::ONE);
    size * (projection_min_width(city) / size.x).max(800. / size.y)
}

pub fn city_scale(elapsed: f64) -> f32 {
    city_scale_for(elapsed, super::maps::CityMap::Procedural)
}
/// Source zoom is magnification; Bevy's orthographic scale is its inverse.
/// The 0.4 opening projection is calibrated against the 2340×1080 London
/// opening, whose circle is ~68px (the later service video uses another zoom).
pub fn city_scale_for(elapsed: f64, city: super::maps::CityMap) -> f32 {
    if city == super::maps::CityMap::London {
        return 0.4 * 1.2 / london_zoom(elapsed);
    }
    let progress = ((elapsed / DAY_SECONDS - 1.) / 55.).clamp(0., 1.);
    1. + (city.rules().maximum_scale - 1.) * (progress * progress * (3. - 2. * progress)) as f32
}
/// Game.GetZoomAtTime, source address 0xf2ccc4: two cosine interpolations,
/// powered by the early/late coefficients, blended over the first 10%.
pub fn london_zoom(elapsed: f64) -> f32 {
    let progress = ((elapsed / DAY_SECONDS - 1.) / 69.).clamp(0., 1.);
    let interpolate = |coefficient| {
        1.2 + (0.5 - 1.2) * (1. - (std::f64::consts::PI * progress.powf(coefficient)).cos()) * 0.5
    };
    let early = interpolate(0.58);
    let late = interpolate(0.375);
    let blend = (progress / 0.1).min(1.);
    (early * (1. - blend) + late * blend) as f32
}
/// The audit has one registered opening origin. Later shifts require matching
/// observations; retain this common coordinate frame instead of inventing pan.
pub fn city_center_for(_elapsed: f64, _city: super::maps::CityMap) -> bevy::prelude::Vec2 {
    bevy::prelude::Vec2::ZERO
}
pub(crate) fn growth_half_size(elapsed: f64, city: super::maps::CityMap) -> bevy::prelude::Vec2 {
    // London bounds come from the opening projection with the native station
    // margin, calibrated at the reference phone aspect ratio.
    let half = if city == super::maps::CityMap::London {
        bevy::prelude::Vec2::new(780., 320.)
    } else {
        bevy::prelude::Vec2::new(380., 220.)
    };
    half * city_scale_for(elapsed, city)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn london_projection_preserves_the_window_aspect_and_opening_growth_bounds() {
        use super::super::maps::CityMap;
        use bevy::prelude::Vec2;
        for window in [Vec2::new(1280., 800.), Vec2::new(2340., 1080.)] {
            let size = projection_size(window, CityMap::London);
            assert!((size.x / size.y - window.x / window.y).abs() < 1e-5);
            let visible_half = size * city_scale_for(0., CityMap::London) * 0.5;
            let growth_half = growth_half_size(0., CityMap::London);
            assert!(visible_half.cmpge(growth_half).all());
        }
    }
    #[test]
    fn london_zoom_uses_69_days_and_reaches_both_declared_endpoints() {
        assert_eq!(london_zoom(0.), 1.2);
        assert_eq!(london_zoom(DAY_SECONDS), 1.2);
        assert_eq!(london_zoom(70. * DAY_SECONDS), 0.5);
        assert!((city_scale_for(0., super::super::maps::CityMap::London) - 0.4).abs() < 1e-6);
        assert!(
            (city_scale_for(70. * DAY_SECONDS, super::super::maps::CityMap::London) - 0.96).abs()
                < 1e-6
        );
        let mut previous = 1.2;
        for tick in 0..=1400 {
            let zoom = london_zoom(tick as f64);
            assert!(zoom <= previous + 1e-6 && (0.5..=1.2).contains(&zoom));
            previous = zoom;
        }
    }
}

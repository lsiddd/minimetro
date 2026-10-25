//! Shared city growth bounds and camera expansion curve.
use super::state::DAY_SECONDS;

/// The city opens over fifty-five days after an initial one-day hold.
/// These scale values are project tuning, not extracted commercial map data.
pub fn city_scale(elapsed: f64) -> f32 {
    city_scale_for(elapsed, super::maps::CityMap::Procedural)
}
pub fn city_scale_for(elapsed: f64, city: super::maps::CityMap) -> f32 {
    let progress = ((elapsed / DAY_SECONDS - 1.) / 55.).clamp(0., 1.);
    1. + (city.rules().maximum_scale - 1.) * (progress * progress * (3. - 2. * progress)) as f32
}

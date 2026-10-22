//! Shared city growth bounds and camera expansion curve.
use super::state::DAY_SECONDS;

/// The city opens over fifty-five days after an initial one-day hold.
/// These scale values are project tuning, not extracted commercial map data.
pub fn city_scale(elapsed: f32) -> f32 {
    let progress = ((elapsed / DAY_SECONDS - 1.) / 55.).clamp(0., 1.);
    1. + 0.8 * progress * progress * (3. - 2. * progress)
}

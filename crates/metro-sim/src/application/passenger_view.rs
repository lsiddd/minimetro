//! Queue visibility is independent of arrival order and boarding priority.
//! Native Station.CalculatePeepAlpha fades overflow; no aggregate count exposes
//! passengers whose glyphs have become invisible.
use crate::game::{passengers::StationQueue, stations::Shape};
use bevy::prelude::*;

/// Normal London desktop queue, including its final faint glyph (index 18).
/// PEEP_STATION_MAX_COUNT=18 is a declaration, not the active alpha cutoff.
pub const QUEUE_GLYPH_LIMIT: usize = 19;

pub fn queue_columns(capacity: usize, mobile: bool) -> usize {
    if mobile {
        (capacity.saturating_mul(3) / 4).clamp(1, 6)
    } else {
        6
    }
}

pub fn queue_visible_limit(capacity: usize, base_capacity: usize, mobile: bool) -> usize {
    let columns = queue_columns(capacity, mobile);
    let last = if mobile {
        columns * (capacity / columns + 1)
    } else {
        capacity.saturating_add(2 * base_capacity)
    };
    last.saturating_add(1)
}

pub fn queue_alpha(index: usize, capacity: usize, base_capacity: usize, mobile: bool) -> f32 {
    if index < capacity {
        return 1.;
    }
    let limit = queue_visible_limit(capacity, base_capacity, mobile);
    if index >= limit {
        return 0.;
    }
    let first = capacity as f64 - 1.;
    let alpha = 255. * (1. - (index as f64 - first) / (limit as f64 - first));
    alpha.clamp(0., 255.).floor() as f32 / 255.
}

pub fn queue_glyph_position_for(
    index: usize,
    interchange: bool,
    capacity: usize,
    mobile: bool,
) -> Vec2 {
    let columns = queue_columns(capacity, mobile);
    // The first row accommodates the corner glyph; subsequent rows turn
    // back across the platform, as in PeepContainer.RepositionPeeps.
    let (row, column) = if index <= columns {
        (0, index)
    } else {
        let offset = index - columns - 1;
        let row = 1 + offset / columns;
        let column = offset % columns;
        (
            row,
            if row % 2 == 1 {
                columns - 1 - column
            } else {
                column
            },
        )
    };
    Vec2::new(
        (if interchange { 22. } else { 17. }) + column as f32 * 9.8,
        5. - row as f32 * 9.8,
    )
}
pub fn queue_glyph_position(index: usize, interchange: bool) -> Vec2 {
    queue_glyph_position_for(index, interchange, 6, false)
}

/// Retained for downstream renderer compatibility; overflow has no count glyphs.
#[derive(Debug, Clone, Copy)]
pub struct QueueCount {
    pub destination: Shape,
    pub count: usize,
    pub position: Vec2,
}
pub fn queue_overflow(_queue: &StationQueue, _interchange: bool) -> Vec<QueueCount> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_overflow_fades_until_its_platform_specific_cutoff() {
        assert_eq!(queue_visible_limit(6, 6, false), 19);
        assert_eq!(queue_visible_limit(18, 6, false), 31);
        assert_eq!(queue_visible_limit(6, 6, true), 9);
        assert_eq!(queue_columns(6, true), 4);
        assert_eq!(queue_alpha(5, 6, 6, false), 1.);
        assert_eq!((queue_alpha(18, 6, 6, false) * 255.).round(), 18.);
        assert_eq!(queue_alpha(19, 6, 6, false), 0.);
        assert_eq!((queue_alpha(8, 6, 6, true) * 255.).round(), 63.);
        assert_eq!(queue_alpha(9, 6, 6, true), 0.);
        assert_eq!(queue_alpha(17, 18, 6, false), 1.);
    }
}

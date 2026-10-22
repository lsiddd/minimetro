//! Personal delivered-passenger records, kept separate from the live score.
use crate::game::{
    maps::{CityMap, MapSelection},
    modes::{GameMode, ModeSelection},
    passengers::PassengerStats,
};
use bevy::prelude::*;
#[derive(Resource, Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Records(pub [u64; 6]);
impl Records {
    fn slot(city: CityMap, mode: GameMode) -> Option<usize> {
        let city = match city {
            CityMap::Procedural => 0,
            CityMap::London => 1,
            CityMap::Paris => 2,
        };
        let mode = match mode {
            GameMode::Normal => 0,
            GameMode::Extreme => 1,
            _ => return None,
        };
        Some(city * 2 + mode)
    }
    pub fn best(self, city: CityMap, mode: GameMode) -> Option<u64> {
        Some(self.0[Self::slot(city, mode)?])
    }
    pub fn submit(&mut self, city: CityMap, mode: GameMode, score: u64) -> bool {
        let Some(slot) = Self::slot(city, mode) else {
            return false;
        };
        if score <= self.0[slot] {
            return false;
        }
        self.0[slot] = score;
        true
    }
}
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RecordsUpdate;
pub struct RecordsPlugin;
impl Plugin for RecordsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Records>()
            .add_systems(PostUpdate, update.in_set(RecordsUpdate));
    }
}
fn update(
    stats: Res<PassengerStats>,
    maps: Res<MapSelection>,
    modes: Res<ModeSelection>,
    mut records: ResMut<Records>,
) {
    // Avoid signalling a resource change when a run has not beaten its record.
    let mut next = *records;
    if next.submit(maps.active, modes.active, stats.delivered) {
        *records = next;
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cities_and_scored_modes_are_independent_and_scores_never_decrease() {
        let mut records = Records::default();
        for (index, city) in CityMap::ALL.into_iter().enumerate() {
            assert!(records.submit(city, GameMode::Normal, 100 + index as u64));
            assert!(records.submit(city, GameMode::Extreme, 50 + index as u64));
            assert!(!records.submit(city, GameMode::Normal, 1));
            assert_eq!(
                records.best(city, GameMode::Normal),
                Some(100 + index as u64)
            );
            assert_eq!(
                records.best(city, GameMode::Extreme),
                Some(50 + index as u64)
            );
            for mode in [GameMode::Creative, GameMode::Endless] {
                assert!(!records.submit(city, mode, u64::MAX));
                assert_eq!(records.best(city, mode), None);
            }
        }
    }
}

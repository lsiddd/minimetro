//! Personal delivered-passenger records, kept separate from the live score.
use crate::game::{
    maps::{CityMap, MapSelection},
    modes::{GameMode, ModeSelection},
    passengers::PassengerStats,
};
use bevy::prelude::*;
#[derive(Resource, Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Records(pub [u64; CityMap::COUNT * 2]);
impl Records {
    fn slot(city: CityMap, mode: GameMode) -> Option<usize> {
        let mode = match mode {
            GameMode::Normal => 0,
            GameMode::Extreme => 1,
            _ => return None,
        };
        Some(city.index() * 2 + mode)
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
#[derive(Resource, Default, Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ScoreScope {
    pub daily: Option<u32>,
    /// A restriction must hold for the whole run, including after save/load.
    pub london_max_crossings: usize,
}
#[derive(
    Resource, Default, Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize,
)]
pub struct AchievementProgress {
    pub london_one_tunnel: bool,
}
impl AchievementProgress {
    pub fn mode_unlocked(self, city: CityMap, mode: GameMode) -> bool {
        city != CityMap::London || mode != GameMode::Extreme || self.london_one_tunnel
    }
}
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RecordsUpdate;
pub struct RecordsPlugin;
impl Plugin for RecordsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Records>()
            .init_resource::<ScoreScope>()
            .init_resource::<AchievementProgress>()
            .add_systems(
                PostUpdate,
                update
                    .in_set(RecordsUpdate)
                    .after(crate::game::terrain::update_usage),
            );
    }
}
fn update(
    stats: Res<PassengerStats>,
    maps: Res<MapSelection>,
    modes: Res<ModeSelection>,
    mut records: ResMut<Records>,
    mut scope: ResMut<ScoreScope>,
    mut achievements: ResMut<AchievementProgress>,
    tunnels: Option<Res<crate::game::terrain::TunnelUsage>>,
) {
    if maps.active == CityMap::London {
        scope.london_max_crossings = scope
            .london_max_crossings
            .max(tunnels.as_ref().map_or(0, |t| t.used));
        if !achievements.london_one_tunnel
            && modes.active == GameMode::Normal
            && scope.daily.is_none()
            && stats.delivered >= 1000
            && scope.london_max_crossings <= 1
        {
            achievements.london_one_tunnel = true;
        }
    }
    if scope.daily.is_some() {
        return;
    }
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

#[cfg(test)]
mod fidelity_tests {
    use super::*;
    #[test]
    fn london_extreme_requires_the_persisted_one_tunnel_achievement() {
        let progress = AchievementProgress::default();
        assert!(progress.mode_unlocked(CityMap::London, GameMode::Normal));
        assert!(progress.mode_unlocked(CityMap::London, GameMode::Creative));
        assert!(!progress.mode_unlocked(CityMap::London, GameMode::Extreme));
        let restored: AchievementProgress = ron::from_str("(london_one_tunnel:true)").unwrap();
        assert!(restored.mode_unlocked(CityMap::London, GameMode::Extreme));
    }
}

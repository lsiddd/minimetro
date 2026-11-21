//! Local daily London challenge. Date and results are isolated from normal records.
//! The first completed score per UTC date is recorded; later replays do not replace it.
//! This local London challenge does not connect to the original online leaderboard.
use crate::game::{
    maps::{CityMap, MapSelection},
    modes::{GameMode, ModeSelection},
    passengers::PassengerStats,
    random::SessionSeed,
    records::ScoreScope,
};
use bevy::prelude::*;
use std::{
    collections::BTreeMap,
    time::{SystemTime, UNIX_EPOCH},
};
#[derive(Resource, Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct DailyChallenge {
    pub date: u32,
    pub results: BTreeMap<u32, u64>,
}
impl Default for DailyChallenge {
    fn default() -> Self {
        Self {
            date: (SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs()
                / 86400) as u32,
            results: BTreeMap::new(),
        }
    }
}
impl DailyChallenge {
    pub fn refresh_date(&mut self) {
        self.date = (SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
            / 86400) as u32;
    }
    pub fn seed(&self) -> u64 {
        0x4c4f_4e44_4f4e_0000 ^ (self.date as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
    }
    pub fn submit(&mut self, date: u32, score: u64) {
        // DailyChallenge.SubmitScore ignores an already recorded local result.
        // Replays remain playable, but never replace the first submitted score.
        self.results.entry(date).or_insert(score);
    }
    pub fn date_label(&self) -> String {
        // Civil date from Unix days (Gregorian calendar, no locale dependence).
        let z = self.date as i64 + 719468;
        let era = z / 146097;
        let doe = z - era * 146097;
        let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
        let mut y = yoe + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = doy - (153 * mp + 2) / 5 + 1;
        let m = mp + if mp < 10 { 3 } else { -9 };
        y += i64::from(m <= 2);
        format!("{y:04}-{m:02}-{d:02}")
    }
}
#[derive(Event)]
pub(super) struct Start;
pub(super) fn start(
    _: On<Start>,
    mut maps: ResMut<MapSelection>,
    mut modes: ResMut<ModeSelection>,
    mut seed: ResMut<SessionSeed>,
    daily: Res<DailyChallenge>,
    mut commands: Commands,
) {
    maps.selected = CityMap::London;
    modes.selected = GameMode::Normal;
    let previous = seed.0;
    seed.0 = Some(daily.seed());
    let date = daily.date;
    commands.trigger(super::reset::ResetSession);
    commands.queue(move |world: &mut World| {
        world.resource_mut::<ScoreScope>().daily = Some(date);
        world.resource_mut::<SessionSeed>().0 = previous;
    });
}
pub(super) fn track(
    scope: Res<ScoreScope>,
    stats: Res<PassengerStats>,
    mode: Res<ModeSelection>,
    state: Res<State<crate::game::state::GameState>>,
    result: Res<crate::game::state::GameResult>,
    mut daily: ResMut<DailyChallenge>,
) {
    if mode.active == GameMode::Normal
        && (*state.get() == crate::game::state::GameState::GameOver || result.station.is_some())
        && let Some(date) = scope.daily
    {
        daily.submit(date, stats.delivered);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dates_seeds_and_results_are_independent_of_score_records() {
        let mut d = DailyChallenge {
            date: 20771,
            results: BTreeMap::new(),
        };
        assert_eq!(d.date_label(), "2026-11-14");
        let seed = d.seed();
        d.submit(d.date, 10);
        d.submit(d.date, 400);
        assert_eq!(d.results[&d.date], 10);
        assert_eq!(seed, d.seed());
        d.date += 1;
        assert_ne!(seed, d.seed());
        d.submit(d.date, 0);
        d.submit(d.date, 1000);
        assert_eq!(d.results[&d.date], 0);
    }
    #[test]
    fn replaying_a_date_repeats_layout_and_daily_scores_never_enter_normal_records() {
        let mut app = crate::build_seeded_headless_app(42);
        app.update();
        app.world_mut().resource_mut::<DailyChallenge>().date = 20771;
        app.world_mut()
            .write_message(super::super::SessionAction::StartDaily);
        app.update();
        app.update();
        let positions = |world: &mut World| {
            let mut points = world
                .query::<&crate::game::stations::Station>()
                .iter(world)
                .map(|s| (s.position.x, s.position.y))
                .collect::<Vec<_>>();
            points.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
            points
        };
        let first = positions(app.world_mut());
        assert_eq!(app.world().resource::<ScoreScope>().daily, Some(20771));
        app.world_mut().resource_mut::<PassengerStats>().delivered = 123;
        app.update();
        assert_eq!(
            app.world()
                .resource::<crate::game::records::Records>()
                .best(CityMap::London, GameMode::Normal),
            Some(0)
        );
        assert!(
            !app.world()
                .resource::<DailyChallenge>()
                .results
                .contains_key(&20771)
        );
        app.world_mut()
            .resource_mut::<NextState<crate::game::state::GameState>>()
            .set(crate::game::state::GameState::GameOver);
        app.update();
        assert_eq!(
            app.world().resource::<DailyChallenge>().results[&20771],
            123
        );
        app.world_mut()
            .write_message(super::super::SessionAction::StartDaily);
        app.update();
        app.update();
        assert_eq!(positions(app.world_mut()), first);
        app.world_mut().resource_mut::<PassengerStats>().delivered = 999;
        app.world_mut()
            .write_message(super::super::SessionAction::NewGame);
        app.update();
        app.update();
        assert_eq!(app.world().resource::<ScoreScope>().daily, None);
        assert_eq!(
            app.world().resource::<DailyChallenge>().results[&20771],
            123
        );
        assert_eq!(
            app.world()
                .resource::<crate::game::records::Records>()
                .best(CityMap::London, GameMode::Normal),
            Some(0)
        );
    }
}

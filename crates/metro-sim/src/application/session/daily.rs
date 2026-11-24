//! Local daily London challenge. Date and results are isolated from normal records.
//! The first completed score per UTC date is recorded; later replays do not replace it.
//! This local London challenge does not connect to the original online leaderboard.
use crate::game::{
    modes::{GameMode, ModeSelection},
    passengers::PassengerStats,
    records::ScoreScope,
    state::{CommandState, GameResult, GameState},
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
        Self::seed_for(self.date)
    }
    pub(super) fn seed_for(date: u32) -> u64 {
        0x4c4f_4e44_4f4e_0000 ^ u64::from(date).wrapping_mul(0x9e37_79b9_7f4a_7c15)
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
pub(super) fn finished(mode: GameMode, state: GameState, result: &GameResult) -> bool {
    mode == GameMode::Normal && (state == GameState::GameOver || result.station.is_some())
}
pub(super) fn track(
    scope: Res<ScoreScope>,
    stats: Res<PassengerStats>,
    mode: Res<ModeSelection>,
    state: CommandState,
    result: Res<GameResult>,
    mut daily: ResMut<DailyChallenge>,
) {
    if let Some(date) = scope.daily
        && finished(mode.active, *state.get(), &result)
        && !daily.results.contains_key(&date)
    {
        daily.submit(date, stats.delivered);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        application::session::SessionAction,
        game::{
            maps::{CityMap, MapSelection},
            passengers::{Passenger, StationQueue},
            random::SessionSeed,
            state::{OVERCROWDING_DEFEAT_SECONDS, Overcrowding},
            stations::{Shape, Station},
        },
    };

    fn act(app: &mut App, action: SessionAction) {
        app.world_mut().write_message(action);
        app.update();
        app.update();
    }

    fn positions(world: &mut World) -> Vec<(f32, f32)> {
        let mut points = world
            .query::<&Station>()
            .iter(world)
            .map(|s| (s.position.x, s.position.y))
            .collect::<Vec<_>>();
        points.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        points
    }

    #[test]
    fn restarting_an_unfinished_daily_keeps_its_date_and_seed_without_submitting() {
        let mut app = crate::build_seeded_headless_app(42);
        app.update();
        app.world_mut().resource_mut::<DailyChallenge>().date = 20771;
        act(&mut app, SessionAction::StartDaily);
        let opening = positions(app.world_mut());
        act(&mut app, SessionAction::Pause);
        app.world_mut().resource_mut::<DailyChallenge>().date = 20772;
        act(&mut app, SessionAction::RestartCurrent);
        assert!(app.world().resource::<DailyChallenge>().results.is_empty());
        assert_eq!(app.world().resource::<ScoreScope>().daily, Some(20771));
        assert_eq!(positions(app.world_mut()), opening);
        assert_eq!(app.world().resource::<SessionSeed>().0, Some(42));

        app.world_mut().resource_mut::<PassengerStats>().delivered = 37;
        let world = app.world_mut();
        let (mut queue, mut pressure) = world
            .query::<(&mut StationQueue, &mut Overcrowding)>()
            .iter_mut(world)
            .next()
            .unwrap();
        let waiting = queue.capacity + 1;
        queue
            .passengers
            .extend(std::iter::repeat_n(Passenger::new(Shape::Square), waiting));
        pressure.seconds = OVERCROWDING_DEFEAT_SECONDS;
        world.run_schedule(FixedUpdate);
        assert!(world.resource::<GameResult>().station.is_some());
        act(&mut app, SessionAction::RestartCurrent);
        assert_eq!(
            app.world().resource::<DailyChallenge>().results.get(&20771),
            Some(&37)
        );
        assert_eq!(app.world().resource::<ScoreScope>().daily, Some(20771));
        assert_eq!(positions(app.world_mut()), opening);
    }

    #[test]
    fn starting_tomorrows_daily_from_game_over_only_submits_the_finished_date() {
        let mut app = crate::build_seeded_headless_app(42);
        app.update();
        app.world_mut().resource_mut::<DailyChallenge>().date = 20771;
        act(&mut app, SessionAction::StartDaily);
        app.world_mut()
            .resource_mut::<NextState<GameState>>()
            .set(GameState::GameOver);
        app.world_mut().resource_mut::<DailyChallenge>().date = 20772;
        act(&mut app, SessionAction::StartDaily);
        assert_eq!(
            app.world().resource::<DailyChallenge>().results,
            BTreeMap::from([(20771, 0)])
        );
        assert_eq!(app.world().resource::<ScoreScope>().daily, Some(20772));
    }

    #[test]
    fn leaving_an_unfinished_daily_for_a_selected_map_discards_its_score() {
        let mut app = crate::build_seeded_headless_app(42);
        app.update();
        act(&mut app, SessionAction::StartDaily);
        app.world_mut().resource_mut::<PassengerStats>().delivered = 17;
        act(&mut app, SessionAction::Menu);
        act(&mut app, SessionAction::NextMap);
        act(&mut app, SessionAction::NewGame);
        assert_eq!(
            app.world().resource::<MapSelection>().active,
            CityMap::Paris
        );
        assert_eq!(app.world().resource::<ScoreScope>().daily, None);
        assert!(app.world().resource::<DailyChallenge>().results.is_empty());
        assert_eq!(
            app.world()
                .resource::<crate::game::records::Records>()
                .best(CityMap::London, GameMode::Normal),
            Some(0)
        );
    }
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
        act(&mut app, SessionAction::StartDaily);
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
        act(&mut app, SessionAction::StartDaily);
        assert_eq!(positions(app.world_mut()), first);
        app.world_mut().resource_mut::<PassengerStats>().delivered = 999;
        act(&mut app, SessionAction::NewGame);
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

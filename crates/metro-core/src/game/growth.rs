//! Station-type queues and randomized spawn times, independent of placement retries.
use crate::game::{random::Random, state::DAY_SECONDS};
use std::collections::VecDeque;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) enum SpawnKind {
    Circle,
    Triangle,
    Square,
    Special,
}
#[derive(Clone, Copy)]
pub(crate) struct GrowthPattern {
    pub days: u32,
    pub randomness: f64,
    pub types: &'static [SpawnKind],
}
// Project tuning. The Workshop guide documents the scheduling mechanism,
// but does not provide the vanilla city's complete schedule tables.
const PATTERNS: [GrowthPattern; 2] = [
    GrowthPattern {
        days: 6,
        randomness: 0.35,
        types: &[
            SpawnKind::Circle,
            SpawnKind::Circle,
            SpawnKind::Circle,
            SpawnKind::Triangle,
        ],
    },
    GrowthPattern {
        days: 8,
        randomness: 0.35,
        types: &[
            SpawnKind::Circle,
            SpawnKind::Triangle,
            SpawnKind::Circle,
            SpawnKind::Circle,
            SpawnKind::Square,
            SpawnKind::Special,
        ],
    },
];
// London 2.57.2, ScheduleDefinition.FromStream (native stream offsets 526–662).
const LONDON_PATTERNS: [GrowthPattern; 3] = [
    GrowthPattern {
        days: 7,
        randomness: 0.,
        types: &[
            SpawnKind::Circle,
            SpawnKind::Circle,
            SpawnKind::Circle,
            SpawnKind::Triangle,
            SpawnKind::Triangle,
        ],
    },
    GrowthPattern {
        days: 13,
        randomness: 0.25,
        types: &[
            SpawnKind::Circle,
            SpawnKind::Circle,
            SpawnKind::Circle,
            SpawnKind::Circle,
            SpawnKind::Circle,
            SpawnKind::Triangle,
            SpawnKind::Triangle,
            SpawnKind::Square,
            SpawnKind::Special,
        ],
    },
    GrowthPattern {
        days: 16,
        randomness: 0.5,
        types: &[
            SpawnKind::Circle,
            SpawnKind::Circle,
            SpawnKind::Circle,
            SpawnKind::Circle,
            SpawnKind::Circle,
            SpawnKind::Triangle,
            SpawnKind::Triangle,
            SpawnKind::Square,
            SpawnKind::Special,
            SpawnKind::Special,
        ],
    },
];
// Paris has a denser, faster-growing network. Exact timings are project tuning.
const DENSE_PATTERNS: [GrowthPattern; 2] = [
    GrowthPattern {
        days: 4,
        randomness: 0.25,
        types: &[
            SpawnKind::Circle,
            SpawnKind::Circle,
            SpawnKind::Triangle,
            SpawnKind::Circle,
        ],
    },
    GrowthPattern {
        days: 6,
        randomness: 0.3,
        types: &[
            SpawnKind::Circle,
            SpawnKind::Triangle,
            SpawnKind::Circle,
            SpawnKind::Square,
            SpawnKind::Circle,
            SpawnKind::Special,
        ],
    },
];
const SPRAWLING_PATTERNS: [GrowthPattern; 2] = [
    GrowthPattern {
        days: 8,
        randomness: 0.35,
        types: &[
            SpawnKind::Circle,
            SpawnKind::Circle,
            SpawnKind::Triangle,
            SpawnKind::Circle,
        ],
    },
    GrowthPattern {
        days: 11,
        randomness: 0.35,
        types: &[
            SpawnKind::Circle,
            SpawnKind::Triangle,
            SpawnKind::Circle,
            SpawnKind::Square,
            SpawnKind::Special,
        ],
    },
];
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct GrowthScheduler {
    random: Random,
    london_pattern: usize,
    london_calendar: bool,
    #[serde(skip, default = "default_patterns")]
    patterns: &'static [GrowthPattern],
    cooldown: f64,
    elapsed: f64,
    next_start: f64,
    pending: VecDeque<(f64, SpawnKind)>,
}
impl GrowthScheduler {
    pub fn tick_for_city(
        &mut self,
        seconds: f64,
        profile: crate::game::maps::GrowthProfile,
    ) -> Vec<SpawnKind> {
        self.london_calendar = profile == crate::game::maps::GrowthProfile::London;
        self.patterns = match profile {
            crate::game::maps::GrowthProfile::London => &LONDON_PATTERNS,
            crate::game::maps::GrowthProfile::Standard => &PATTERNS,
            crate::game::maps::GrowthProfile::Dense => &DENSE_PATTERNS,
            crate::game::maps::GrowthProfile::Sprawling => &SPRAWLING_PATTERNS,
        };
        self.tick(seconds)
    }
    pub(crate) fn save_valid(&self) -> bool {
        self.london_pattern < LONDON_PATTERNS.len()
            && [self.cooldown, self.elapsed, self.next_start]
                .into_iter()
                .all(|v| v.is_finite() && (0. ..=1e10).contains(&v))
            && self.next_start >= self.elapsed
            && self
                .pending
                .front()
                .is_none_or(|(time, _)| *time >= self.elapsed - 1e-8)
            && self.pending.len() <= 10_000
            && self
                .pending
                .iter()
                .all(|(time, _)| time.is_finite() && *time >= 0.)
            && self
                .pending
                .iter()
                .zip(self.pending.iter().skip(1))
                .all(|(a, b)| a.0 <= b.0)
    }
    pub fn seeded(seed: u64) -> Self {
        Self::with_patterns(seed ^ 0x9e3779b97f4a7c15, &PATTERNS, 0)
    }
    pub fn with_patterns(
        seed: u64,
        patterns: &'static [GrowthPattern],
        cooldown_days: u32,
    ) -> Self {
        assert!(
            !patterns.is_empty()
                && patterns.iter().all(|pattern| pattern.days > 0
                    && !pattern.types.is_empty()
                    && (0. ..=1.).contains(&pattern.randomness))
        );
        Self {
            random: Random::seeded(seed),
            london_pattern: 0,
            london_calendar: false,
            patterns,
            cooldown: f64::from(cooldown_days) * DAY_SECONDS,
            elapsed: 0.,
            next_start: 0.,
            pending: VecDeque::new(),
        }
    }
    pub fn tick(&mut self, seconds: f64) -> Vec<SpawnKind> {
        if !seconds.is_finite() || seconds <= 0. {
            return Vec::new();
        }
        self.elapsed += seconds;
        let mut due = Vec::new();
        loop {
            if self
                .pending
                .front()
                .is_some_and(|(at, _)| *at <= self.elapsed + 1e-9)
            {
                due.push(self.pending.pop_front().unwrap().1);
            } else if self.pending.is_empty() && self.next_start <= self.elapsed {
                self.begin();
            } else {
                return due;
            }
        }
    }
    fn begin(&mut self) {
        if self.london_calendar {
            self.begin_london();
            return;
        }
        let pattern = self.patterns[self.random.index(self.patterns.len())];
        let duration = f64::from(pattern.days) * DAY_SECONDS;
        let mut random_times = (0..pattern.types.len())
            .map(|_| f64::from(self.random.unit()) * duration)
            .collect::<Vec<_>>();
        random_times.sort_by(f64::total_cmp);
        for (index, (kind, random)) in pattern.types.iter().zip(random_times).enumerate() {
            let regular = duration * (index + 1) as f64 / pattern.types.len() as f64;
            let time = regular * (1. - pattern.randomness) + random * pattern.randomness;
            self.pending.push_back((self.next_start + time, *kind));
        }
        self.next_start =
            self.pending.back().unwrap().0.max(self.next_start + 1e-9) + self.cooldown;
    }
    fn begin_london(&mut self) {
        // Native CityPlanner.AddNextStationSpawnSchedule advances to the last
        // table and keeps repeating it. It shuffles the type queue, interpolates
        // integer-hour midpoints with sorted integer draws, and rounds ties even.
        let pattern = LONDON_PATTERNS[self.london_pattern.min(LONDON_PATTERNS.len() - 1)];
        self.london_pattern = (self.london_pattern + 1).min(LONDON_PATTERNS.len() - 1);
        let mut kinds = pattern.types.to_vec();
        for index in (1..kinds.len()).rev() {
            let other = self.random.index(index + 1);
            kinds.swap(index, other);
        }
        let interval = pattern.days * 24 / kinds.len() as u32;
        let duration = interval * kinds.len() as u32;
        let mut draws = (0..kinds.len())
            .map(|_| self.random.index(duration as usize) as f64)
            .collect::<Vec<_>>();
        draws.sort_by(f64::total_cmp);
        for (index, (kind, draw)) in kinds.into_iter().zip(draws).enumerate() {
            let regular = (interval / 2) as f64 + index as f64 * f64::from(interval);
            let hour =
                (regular * (1. - pattern.randomness) + draw * pattern.randomness).round_ties_even();
            self.pending
                .push_back((self.next_start + hour / 24. * DAY_SECONDS, kind));
        }
        self.next_start += f64::from(duration) / 24. * DAY_SECONDS + self.cooldown;
    }
    pub(crate) fn advance_before_event(&mut self, delta: f64) -> bool {
        let next = self.elapsed + delta;
        if self
            .pending
            .front()
            .map_or(self.next_start <= next, |(at, _)| *at <= next + 1e-9)
        {
            return false;
        }
        self.elapsed = next;
        true
    }

    pub(crate) fn elapsed(&self) -> f64 {
        self.elapsed
    }
}
impl Default for GrowthScheduler {
    fn default() -> Self {
        Self {
            random: Random::default(),
            london_pattern: 0,
            london_calendar: false,
            patterns: &PATTERNS,
            cooldown: 0.,
            elapsed: 0.,
            next_start: 0.,
            pending: VecDeque::new(),
        }
    }
}

fn default_patterns() -> &'static [GrowthPattern] {
    &PATTERNS
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn london_first_agenda_uses_native_midpoint_hours_and_never_randomly_skips_to_a_later_pattern()
    {
        let mut scheduler = GrowthScheduler::seeded(42);
        assert!(
            scheduler
                .tick_for_city(0.001, crate::game::maps::GrowthProfile::London)
                .is_empty()
        );
        let hours = scheduler
            .pending
            .iter()
            .map(|(at, _)| at / DAY_SECONDS * 24.)
            .collect::<Vec<_>>();
        assert_eq!(hours, [16., 49., 82., 115., 148.]);
        assert_eq!(
            scheduler
                .pending
                .iter()
                .filter(|(_, kind)| *kind == SpawnKind::Circle)
                .count(),
            3
        );
        assert_eq!(
            scheduler
                .pending
                .iter()
                .filter(|(_, kind)| *kind == SpawnKind::Triangle)
                .count(),
            2
        );
        assert!((scheduler.next_start / DAY_SECONDS * 24. - 165.).abs() < 1e-9);
    }
    #[test]
    fn london_calendar_retains_shuffled_types_and_integer_hour_draws_across_restore() {
        let mut original = GrowthScheduler::seeded(91);
        original.tick_for_city(9. * DAY_SECONDS, crate::game::maps::GrowthProfile::London);
        let mut restored: GrowthScheduler =
            ron::from_str(&ron::to_string(&original).unwrap()).unwrap();
        for _ in 0..4000 {
            assert_eq!(
                original.tick_for_city(0.25, crate::game::maps::GrowthProfile::London),
                restored.tick_for_city(0.25, crate::game::maps::GrowthProfile::London)
            );
        }
        assert!(original.save_valid());
    }
    #[test]
    fn dense_city_grows_faster_and_retains_its_calendar_across_save_load() {
        use crate::game::maps::GrowthProfile;
        let mut standard = GrowthScheduler::seeded(42);
        let mut dense = GrowthScheduler::seeded(42);
        let normal_count = standard.tick_for_city(120., GrowthProfile::Standard).len();
        let dense_count = dense.tick_for_city(120., GrowthProfile::Dense).len();
        assert!(dense_count > normal_count);
        let mut restored: GrowthScheduler =
            ron::from_str(&ron::to_string(&dense).unwrap()).unwrap();
        for _ in 0..1000 {
            assert_eq!(
                dense.tick_for_city(0.5, GrowthProfile::Dense),
                restored.tick_for_city(0.5, GrowthProfile::Dense)
            );
        }
    }
    #[test]
    fn a_saved_mid_pattern_scheduler_keeps_its_rng_and_pending_calendar() {
        let mut original = GrowthScheduler::seeded(713);
        original.tick(37.125);
        let text = ron::to_string(&original).unwrap();
        let mut restored: GrowthScheduler = ron::from_str(&text).unwrap();
        assert!(restored.save_valid());
        for _ in 0..6000 {
            assert_eq!(original.tick(0.125), restored.tick(0.125));
        }
    }
    const TYPES: &[SpawnKind] = &[
        SpawnKind::Circle,
        SpawnKind::Triangle,
        SpawnKind::Square,
        SpawnKind::Special,
    ];
    const REGULAR: &[GrowthPattern] = &[GrowthPattern {
        days: 6,
        randomness: 0.,
        types: TYPES,
    }];
    #[test]
    fn a_regular_six_day_pattern_emits_each_type_every_day_and_a_half() {
        let mut schedule = GrowthScheduler::with_patterns(42, REGULAR, 0);
        for kind in TYPES.iter().cycle().take(12) {
            assert!(schedule.tick(1.5 * DAY_SECONDS - 0.01).is_empty());
            assert_eq!(schedule.tick(0.01), [*kind]);
        }
    }
    #[test]
    fn split_updates_and_catch_up_produce_the_same_queues_without_lost_events() {
        let mut fine = GrowthScheduler::seeded(42);
        let mut coarse = GrowthScheduler::seeded(42);
        let events = (0..36_000)
            .flat_map(|_| fine.tick(1. / 60.))
            .collect::<Vec<_>>();
        assert_eq!(events, coarse.tick(600.));
        assert!(events.len() > 16);
        assert_eq!(fine.tick(120.), coarse.tick(120.));
    }
    #[test]
    fn random_timing_keeps_the_type_order_and_stays_inside_the_pattern_duration() {
        const RANDOM: &[GrowthPattern] = &[GrowthPattern {
            days: 6,
            randomness: 1.,
            types: TYPES,
        }];
        let mut schedule = GrowthScheduler::with_patterns(42, RANDOM, 0);
        schedule.tick(0.001);
        let events = schedule.pending.iter().copied().collect::<Vec<_>>();
        assert_eq!(
            events.iter().map(|(_, kind)| *kind).collect::<Vec<_>>(),
            TYPES
        );
        assert!(events.windows(2).all(|pair| pair[0].0 <= pair[1].0));
        assert!(
            events
                .iter()
                .all(|(time, _)| (0. ..6. * DAY_SECONDS).contains(time))
        );
        assert!(
            events
                .windows(2)
                .any(|pair| ((pair[1].0 - pair[0].0) - 1.5 * DAY_SECONDS).abs() > 1.)
        );
    }
    #[test]
    fn cooldown_begins_when_the_last_station_of_the_previous_pattern_is_due() {
        let mut schedule = GrowthScheduler::with_patterns(42, REGULAR, 2);
        assert_eq!(schedule.tick(6. * DAY_SECONDS), TYPES);
        assert!(schedule.tick(2. * DAY_SECONDS).is_empty());
        assert!(schedule.tick(1.5 * DAY_SECONDS - 0.01).is_empty());
        assert_eq!(schedule.tick(0.01), [SpawnKind::Circle]);
    }
}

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
        self.patterns = match profile {
            crate::game::maps::GrowthProfile::Standard => &PATTERNS,
            crate::game::maps::GrowthProfile::Dense => &DENSE_PATTERNS,
            crate::game::maps::GrowthProfile::Sprawling => &SPRAWLING_PATTERNS,
        };
        self.tick(seconds)
    }
    pub(crate) fn save_valid(&self) -> bool {
        [self.cooldown, self.elapsed, self.next_start]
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
            patterns,
            cooldown: f64::from(cooldown_days) * f64::from(DAY_SECONDS),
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
        let pattern = self.patterns[self.random.index(self.patterns.len())];
        let duration = f64::from(pattern.days) * f64::from(DAY_SECONDS);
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
}
impl Default for GrowthScheduler {
    fn default() -> Self {
        Self {
            random: Random::default(),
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
            assert!(schedule.tick(17.99).is_empty());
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
        assert!(events.len() > 24);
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
        assert!(events.iter().all(|(time, _)| (0. ..72.).contains(time)));
        assert!(
            events
                .windows(2)
                .any(|pair| ((pair[1].0 - pair[0].0) - 18.).abs() > 1.)
        );
    }
    #[test]
    fn cooldown_begins_when_the_last_station_of_the_previous_pattern_is_due() {
        let mut schedule = GrowthScheduler::with_patterns(42, REGULAR, 2);
        assert_eq!(schedule.tick(72.), TYPES);
        assert!(schedule.tick(24.).is_empty());
        assert!(schedule.tick(17.99).is_empty());
        assert_eq!(schedule.tick(0.01), [SpawnKind::Circle]);
    }
}

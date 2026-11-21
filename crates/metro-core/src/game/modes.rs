//! Session modes and rolling throughput for the endless efficiency budget.
use crate::game::{
    passengers::{PassengerStats, StationQueue},
    state::{DAY_SECONDS, GameClock, LifecycleSet},
};
use bevy::prelude::*;
use std::collections::VecDeque;

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum GameMode {
    #[default]
    Normal,
    Endless,
    Extreme,
    Creative,
}
impl GameMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::Normal => "NORMAL",
            Self::Endless => "INFINITO",
            Self::Extreme => "EXTREMO",
            Self::Creative => "CRIATIVO",
        }
    }
    pub fn next(self) -> Self {
        match self {
            Self::Normal => Self::Endless,
            Self::Endless => Self::Extreme,
            Self::Extreme => Self::Creative,
            Self::Creative => Self::Normal,
        }
    }
    pub fn allows_line_change(
        self,
        previous: &crate::game::network::Line,
        next: &crate::game::network::Line,
    ) -> bool {
        if self != Self::Extreme || previous.stops.is_empty() {
            return true;
        }
        if previous.closed {
            return previous == next;
        }
        next.stops
            .windows(previous.stops.len())
            .any(|stops| stops == previous.stops)
    }
}
#[derive(Resource, Default, Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ModeSelection {
    pub selected: GameMode,
    pub active: GameMode,
}
#[derive(Resource, Default, Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Efficiency {
    deliveries: VecDeque<(f64, u64)>,
    last_delivered: u64,
    recent: u64,
    #[serde(default)]
    waiting: u64,
    pub rewards: usize,
    #[serde(default)]
    pub now: f64,
}
impl Efficiency {
    /// A public score gives the cumulative total, but no timestamps for past deliveries.
    pub fn from_public_score(delivered: u64, now: f64) -> Self {
        Self {
            last_delivered: delivered,
            now,
            ..Self::default()
        }
    }
    pub(crate) fn migrate_legacy_clock(&mut self, factor: f64) {
        self.now *= factor;
        for (time, _) in &mut self.deliveries {
            *time *= factor;
        }
    }
    pub(crate) fn save_valid(&self) -> bool {
        self.now.is_finite()
            && self.now >= 0.
            && self.rewards <= 1_000_000
            && self.deliveries.len() <= 1_000_000
            && self
                .deliveries
                .iter()
                .all(|(time, _)| time.is_finite() && *time >= 0.)
            && self
                .deliveries
                .iter()
                .zip(self.deliveries.iter().skip(1))
                .all(|(a, b)| a.0 <= b.0)
            && self
                .deliveries
                .iter()
                .try_fold(0u64, |sum, (_, n)| sum.checked_add(*n))
                == Some(self.recent)
    }
    pub fn per_day(&self) -> f32 {
        // Transcribed from ScoreController.get_RollingScore / DiscreteRollingScore.
        // Recent deliveries have a linear weight; the busiest 24h bin caps it.
        // A queue penalty is not present in the recovered function.
        if self.now < DAY_SECONDS {
            return self.recent as f32;
        }
        let days = (self.now / DAY_SECONDS).min(7.);
        let start = self.now - days * DAY_SECONDS;
        let mut weighted = 0.;
        let mut maximum = 0u64;
        let bins = days.ceil() as usize;
        for bin in 0..bins {
            let end = self.now - bin as f64 * DAY_SECONDS;
            let begin = end - DAY_SECONDS;
            let count = self
                .deliveries
                .iter()
                .filter(|(t, _)| *t > begin && *t <= end)
                .map(|(_, n)| *n)
                .sum();
            maximum = maximum.max(count);
        }
        for (time, count) in &self.deliveries {
            weighted += *count as f64 * 2. * (*time - start).max(0.) / (days * DAY_SECONDS);
        }
        (weighted / days).min(maximum as f64).ceil() as f32
    }
    pub fn next_target(&self) -> f32 {
        const TARGETS: [f32; 21] = [
            5., 10., 15., 20., 24., 28., 33., 36., 39., 43., 47., 52., 56., 60., 65., 75., 90.,
            105., 120., 135., 150.,
        ];
        TARGETS.get(self.rewards).copied().unwrap_or_else(|| {
            // Constants.ZenMilestone: the increments beyond the table are 15,16,17…
            let n = (self.rewards - TARGETS.len() + 1) as f32;
            150. + 15. * n + n * (n - 1.) * 0.5
        })
    }
    fn record(&mut self, now: f64, delivered: u64, waiting: u64) {
        if delivered < self.last_delivered {
            *self = Self::default();
        }
        self.now = now;
        self.waiting = waiting;
        let count = delivered - self.last_delivered;
        self.last_delivered = delivered;
        if count > 0 {
            self.deliveries.push_back((now, count));
            self.recent += count;
        }
        while self
            .deliveries
            .front()
            .is_some_and(|(time, _)| *time <= now - DAY_SECONDS * 7.)
        {
            self.recent -= self.deliveries.pop_front().unwrap().1;
        }
    }
}
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EfficiencySet;
pub fn register(app: &mut App) {
    app.init_resource::<ModeSelection>()
        .init_resource::<Efficiency>()
        .add_systems(
            FixedUpdate,
            track_efficiency
                .after(LifecycleSet)
                .in_set(EfficiencySet)
                .run_if(crate::game::state::simulation_running),
        );
}
fn track_efficiency(
    clock: Res<GameClock>,
    stats: Option<Res<PassengerStats>>,
    mut efficiency: ResMut<Efficiency>,
    queues: Query<&StationQueue>,
) {
    if let Some(stats) = stats {
        efficiency.record(
            clock.elapsed,
            stats.delivered,
            queues.iter().map(|q| q.passengers.len() as u64).sum(),
        );
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn recovered_milestones_include_the_tail_and_use_zero_based_indexing() {
        let mut e = Efficiency::default();
        for (index, expected) in [
            (0, 5.),
            (1, 10.),
            (4, 24.),
            (20, 150.),
            (21, 165.),
            (22, 181.),
            (23, 198.),
        ] {
            e.rewards = index;
            assert_eq!(e.next_target(), expected);
        }
    }
    #[test]
    fn rolling_score_weights_delivery_age_caps_the_day_and_has_no_queue_penalty() {
        let mut e = Efficiency::default();
        e.record(1., 70, 0);
        assert_eq!(e.per_day(), 70.);
        e.record(2., 70, 100);
        assert_eq!(e.per_day(), 70.);
        e.record(40., 70, 0);
        assert_eq!(e.per_day(), 2.);
        e.record(141., 70, 0);
        assert_eq!(e.per_day(), 0.);
        let restored: Efficiency = ron::from_str(&ron::to_string(&e).unwrap()).unwrap();
        assert!(restored.save_valid());
        assert_eq!(restored.per_day(), e.per_day());
    }
}

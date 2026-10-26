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
}
impl Efficiency {
    pub(crate) fn save_valid(&self) -> bool {
        self.rewards <= 1_000_000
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
        // Wiki specifies a queue penalty, but no exact formula. One waiting
        // passenger offsets one recent delivery; empty queues retain throughput.
        self.recent.saturating_sub(self.waiting) as f32 / 7.0
    }
    pub fn next_target(&self) -> f32 {
        // Historical developer-published targets; tuning remains independent.
        const TARGETS: [f32; 17] = [
            4., 8., 13., 19., 24., 27., 33., 36., 39., 43., 47., 52., 56., 60., 65., 75., 90.,
        ];
        TARGETS
            .get(self.rewards)
            .copied()
            .unwrap_or_else(|| 90. + (self.rewards - 16) as f32 * 15.)
    }
    fn record(&mut self, now: f64, delivered: u64, waiting: u64) {
        if delivered < self.last_delivered {
            *self = Self::default();
        }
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
    fn efficiency_falls_with_backlog_recovers_and_survives_serialization() {
        let mut efficiency = Efficiency::default();
        efficiency.record(1., 70, 0);
        assert_eq!(efficiency.per_day(), 10.);
        efficiency.record(2., 70, 35);
        assert_eq!(efficiency.per_day(), 5.);
        let saved = ron::to_string(&efficiency).unwrap();
        let mut restored: Efficiency = ron::from_str(&saved).unwrap();
        assert_eq!(restored.per_day(), 5.);
        assert!(restored.save_valid());
        restored.record(3., 70, 100);
        assert_eq!(restored.per_day(), 0.);
        restored.record(4., 70, 0);
        assert_eq!(restored.per_day(), 10.);
        restored.record(86., 70, 0);
        assert_eq!(restored.per_day(), 0.);
        let legacy: Efficiency =
            ron::from_str("(deliveries:[],last_delivered:0,recent:0,rewards:0)").unwrap();
        assert_eq!(legacy.per_day(), 0.);
    }
    #[test]
    fn throughput_uses_a_rolling_week_and_expires_old_deliveries() {
        let mut efficiency = Efficiency::default();
        efficiency.record(1., 28, 0);
        assert_eq!(efficiency.per_day(), 4.);
        efficiency.record(40., 42, 0);
        assert_eq!(efficiency.per_day(), 6.);
        efficiency.record(85., 42, 0);
        assert_eq!(efficiency.per_day(), 2.);
        efficiency.record(124., 42, 0);
        assert_eq!(efficiency.per_day(), 0.);
    }
}

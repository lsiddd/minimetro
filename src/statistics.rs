//! Daily session history, independent of presentation and persistent score records.
use crate::{
    passengers::{Onboard, PassengerStats, StationQueue},
    state::GameClock,
    stations::Station,
};
use bevy::prelude::*;
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DaySample {
    pub day: u32,
    pub delivered: u64,
    pub delivered_distance: f64,
    pub train_distance: f64,
    pub delivered_waiting: f64,
    pub delivered_transfers: u64,
    pub waiting: usize,
    pub riding: usize,
    pub stations: usize,
    pub capacity: usize,
    pub track_length: f64,
}
#[derive(Resource, Default, Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SessionHistory {
    pub days: Vec<DaySample>,
    pub peak_station_queue: usize,
    #[serde(skip)]
    cached_track_length: f64,
}
impl SessionHistory {
    fn record(&mut self, sample: DaySample, largest_queue: usize) {
        self.peak_station_queue = self.peak_station_queue.max(largest_queue);
        if let Some(previous) = self
            .days
            .last_mut()
            .filter(|previous| previous.day == sample.day)
        {
            *previous = sample;
        } else {
            self.days.push(sample);
        }
    }
    pub fn value(&self, index: usize, metric: GraphMetric) -> f64 {
        let sample = &self.days[index];
        match metric {
            GraphMetric::DailyTrips => self.daily_deliveries(index) as f64,
            GraphMetric::Distance => self.daily_trip_distance(index),
            GraphMetric::Waiting => self.daily_waiting(index),
            GraphMetric::Transfers => self.daily_transfers(index),
            GraphMetric::Stations => sample.stations as f64,
            GraphMetric::TotalTrips => sample.delivered as f64,
            GraphMetric::TrackLength => sample.track_length,
            GraphMetric::Capacity => sample.capacity as f64,
            GraphMetric::UsedCapacity => sample.riding as f64,
        }
    }
    pub fn daily_waiting(&self, index: usize) -> f64 {
        let waiting = self.days[index].delivered_waiting
            - index
                .checked_sub(1)
                .map_or(0., |previous| self.days[previous].delivered_waiting);
        if self.daily_deliveries(index) == 0 {
            0.
        } else {
            waiting.max(0.) / self.daily_deliveries(index) as f64
        }
    }
    pub fn daily_transfers(&self, index: usize) -> f64 {
        let transfers = self.days[index].delivered_transfers.saturating_sub(
            index
                .checked_sub(1)
                .map_or(0, |previous| self.days[previous].delivered_transfers),
        );
        if self.daily_deliveries(index) == 0 {
            0.
        } else {
            transfers as f64 / self.daily_deliveries(index) as f64
        }
    }
    pub fn daily_trip_distance(&self, index: usize) -> f64 {
        let distance = self.days[index].delivered_distance
            - index
                .checked_sub(1)
                .map_or(0., |previous| self.days[previous].delivered_distance);
        let trips = self.daily_deliveries(index);
        if trips == 0 {
            0.
        } else {
            distance.max(0.) / trips as f64
        }
    }
    pub fn daily_deliveries(&self, index: usize) -> u64 {
        self.days[index].delivered.saturating_sub(
            index
                .checked_sub(1)
                .map_or(0, |previous| self.days[previous].delivered),
        )
    }
}
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphMetric {
    #[default]
    Distance,
    Waiting,
    Transfers,
    Stations,
    TotalTrips,
    TrackLength,
    Capacity,
    UsedCapacity,
    DailyTrips,
}
impl GraphMetric {
    pub const ALL: [Self; 9] = [
        Self::Distance,
        Self::Waiting,
        Self::Transfers,
        Self::Stations,
        Self::TotalTrips,
        Self::TrackLength,
        Self::Capacity,
        Self::UsedCapacity,
        Self::DailyTrips,
    ];
    pub fn index(self) -> usize {
        Self::ALL.iter().position(|metric| *metric == self).unwrap()
    }
    pub fn next(self) -> Self {
        Self::ALL
            [(Self::ALL.iter().position(|metric| *metric == self).unwrap() + 1) % Self::ALL.len()]
    }
    pub fn previous(self) -> Self {
        Self::ALL[(Self::ALL.iter().position(|metric| *metric == self).unwrap() + Self::ALL.len()
            - 1)
            % Self::ALL.len()]
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::DailyTrips => "VIAGENS POR DIA",
            Self::Distance => "DISTÂNCIA MÉDIA DE VIAGEM",
            Self::Waiting => "ESPERA MÉDIA",
            Self::Transfers => "BALDEAÇÕES POR VIAGEM",
            Self::Stations => "ESTAÇÕES",
            Self::TotalTrips => "VIAGENS ACUMULADAS",
            Self::TrackLength => "EXTENSÃO DAS LINHAS",
            Self::Capacity => "CAPACIDADE TOTAL",
            Self::UsedCapacity => "CAPACIDADE OCUPADA",
        }
    }
}
#[derive(Resource)]
pub struct StatisticsView {
    pub return_to: crate::state::GameState,
    pub metric: GraphMetric,
    pub enabled: [bool; GraphMetric::ALL.len()],
}
impl Default for StatisticsView {
    fn default() -> Self {
        Self {
            return_to: crate::state::GameState::Menu,
            metric: GraphMetric::Distance,
            enabled: [true, false, false, true, true, false, false, false, false],
        }
    }
}
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StatisticsSet;
pub struct StatisticsPlugin;
impl Plugin for StatisticsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<SessionHistory>()
            .add_systems(FixedUpdate, sample.after(crate::state::LifecycleSet))
            .add_systems(
                Update,
                sample
                    .in_set(StatisticsSet)
                    .after(crate::session::SessionActionsSet),
            );
    }
}
fn sample(
    clock: Res<GameClock>,
    stats: Res<PassengerStats>,
    status: Res<crate::session::SessionStatus>,
    stations: Query<&StationQueue, With<Station>>,
    trains: Query<&Onboard, With<crate::simulation::Train>>,
    mut history: ResMut<SessionHistory>,
    network_samples: (Res<crate::network::Network>, Query<(Entity, Ref<Station>)>),
) {
    if !status.started {
        return;
    }
    let (network, positions) = network_samples;
    if history.days.is_empty()
        || network.is_changed()
        || positions.iter().any(|(_, station)| station.is_changed())
    {
        let mut length = 0.;
        for (line, route) in network.lines.iter().enumerate() {
            if route.stops.len() < 2 {
                continue;
            }
            for index in 0..route.stops.len() - 1 + usize::from(route.closed) {
                let from = route.stops[index];
                let to = route.stops[(index + 1) % route.stops.len()];
                if let Some(path) = crate::tracks::path_for(&network, line, from, to, |entity| {
                    positions
                        .get(entity)
                        .ok()
                        .map(|(_, station)| station.position)
                }) {
                    length += path.length as f64;
                }
            }
        }
        history.cached_track_length = length;
    }
    let track_length = history.cached_track_length;
    let waiting = stations.iter().map(|queue| queue.passengers.len()).sum();
    let largest = stations
        .iter()
        .map(|queue| queue.passengers.len())
        .max()
        .unwrap_or(0);
    history.record(
        DaySample {
            day: clock.day(),
            delivered: stats.delivered,
            delivered_distance: stats.delivered_distance,
            train_distance: stats.train_distance,
            delivered_waiting: stats.delivered_waiting,
            delivered_transfers: stats.delivered_transfers,
            waiting,
            riding: trains.iter().map(|train| train.passengers.len()).sum(),
            stations: stations.iter().count(),
            capacity: trains.iter().map(|train| train.capacity).sum(),
            track_length,
        },
        largest,
    );
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn updates_today_preserves_previous_days_and_counts_daily_deliveries() {
        let mut history = SessionHistory::default();
        history.record(
            DaySample {
                day: 1,
                delivered: 5,
                delivered_distance: 100.,
                waiting: 7,
                ..default()
            },
            5,
        );
        history.record(
            DaySample {
                day: 1,
                delivered: 12,
                delivered_distance: 360.,
                delivered_waiting: 30.,
                delivered_transfers: 6,
                waiting: 2,
                ..default()
            },
            2,
        );
        history.record(
            DaySample {
                day: 2,
                delivered: 20,
                delivered_distance: 760.,
                delivered_waiting: 70.,
                delivered_transfers: 14,
                waiting: 4,
                ..default()
            },
            4,
        );
        assert_eq!(history.days.len(), 2);
        assert_eq!(history.daily_deliveries(0), 12);
        assert_eq!(history.daily_deliveries(1), 8);
        assert_eq!(history.value(0, GraphMetric::DailyTrips), 12.);
        assert_eq!(history.value(1, GraphMetric::DailyTrips), 8.);
        assert_eq!(history.daily_trip_distance(0), 30.);
        assert_eq!(history.daily_trip_distance(1), 50.);
        assert_eq!(history.daily_waiting(0), 2.5);
        assert_eq!(history.daily_waiting(1), 5.);
        assert_eq!(history.daily_transfers(0), 0.5);
        assert_eq!(history.daily_transfers(1), 1.);
        assert_eq!(history.peak_station_queue, 5);
        assert_eq!(history.days[0].waiting, 2);
    }
}

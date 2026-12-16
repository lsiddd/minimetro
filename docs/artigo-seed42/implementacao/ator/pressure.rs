//! Optional public congestion descriptors for the dispatch policy.
use metro_sim::application::agent::PublicObservation;
use std::collections::HashMap;

pub const EXTRA_WEIGHTS: usize = 15;

struct StationPressure {
    ring: f32,
    urgency: f32,
    excess: f32,
    recent_pickup: f32,
}

pub(super) struct Congestion {
    weights: [f32; EXTRA_WEIGHTS],
    stations: Vec<StationPressure>,
    passengers: [f32; 7],
    donor_pressure: [f32; 7],
}

impl Congestion {
    pub fn new(
        weights: &[f64],
        obs: &PublicObservation,
        last_pickup: &HashMap<u64, u64>,
        lines: &[Vec<usize>],
        fleets: &[usize],
    ) -> Option<Self> {
        let weights: &[f64; EXTRA_WEIGHTS] = weights.try_into().ok()?;
        let stations = obs
            .stations
            .iter()
            .map(|station| {
                let ring = station.pressure;
                let capacity = if station.interchange { 18. } else { 6. };
                let recent_pickup = last_pickup.get(&station.id).map_or(0., |tick| {
                    1. / (1. + obs.tick.saturating_sub(*tick) as f32 / 80.)
                });
                StationPressure {
                    ring,
                    urgency: 1. / (1.05 - ring.min(1.)) - 1. / 1.05,
                    excess: (station.queue.len() as f32 - capacity).max(0.),
                    recent_pickup,
                }
            })
            .collect();
        let mut passengers = [0.; 7];
        let mut donor_pressure = [0.; 7];
        for (index, stops) in lines.iter().enumerate() {
            if stops.len() < 2 || fleets[index] == 0 {
                continue;
            }
            passengers[index] = obs
                .trains
                .iter()
                .filter(|t| t.line == index)
                .map(|t| t.passengers.iter().map(Vec::len).sum::<usize>() as f32)
                .sum();
            donor_pressure[index] = stops
                .iter()
                .map(|&s| obs.stations[s].pressure.powi(2))
                .sum::<f32>()
                / fleets[index] as f32;
        }
        Some(Self {
            weights: weights.map(|w| w as f32),
            stations,
            passengers,
            donor_pressure,
        })
    }

    pub fn service_score(
        &self,
        base: f32,
        origin: usize,
        line: usize,
        boardable: f32,
        redraw: bool,
    ) -> f32 {
        let s = &self.stations[origin];
        let w = &self.weights;
        let clears = boardable.min(6.) >= s.excess.max(1.);
        base + w[0] * s.urgency * boardable.min(6.) / 6.
            + w[1] * s.urgency * f32::from(clears)
            + w[2] * s.recent_pickup
            + w[3] * s.recent_pickup * s.urgency
            + w[4] * f32::from(redraw) * self.passengers[line] / 12.
            + w[5] * boardable.min(s.excess) / 6.
    }

    pub fn interchange_score(&self, base: f32, origin: usize, stock: usize, unserved: bool) -> f32 {
        let s = &self.stations[origin];
        let w = &self.weights;
        base + w[6]
            + w[7] * s.urgency
            + w[8] * stock as f32 * s.ring
            + w[9] * f32::from(s.ring >= 0.95)
            + w[10] * s.urgency * f32::from(unserved)
            + w[11] * s.urgency * (s.excess / 6.)
    }

    pub fn vehicle_score(
        &self,
        base: f32,
        origin: usize,
        source: usize,
        line: usize,
        onboard: f32,
        redraw: bool,
    ) -> f32 {
        let w = &self.weights;
        base + w[12] * self.donor_pressure[source] * f32::from(source != line)
            + w[13] * (onboard / 6.) * f32::from(redraw)
            + w[14] * self.stations[origin].urgency * f32::from(onboard == 0.)
    }
}

//! One-dimensional train kinematics, shared by movement and journey forecasts.
use bevy::prelude::*;

pub const MAX_SPEED: f32 = 65.;
pub const ACCELERATION: f32 = 65.;
pub const DECELERATION: f32 = 130.;

#[derive(Component, Debug, Default, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct TrainMotion {
    pub speed: f32,
    #[serde(default)]
    pub shinkansen: Option<bool>,
    /// A service decision is retained once braking for this station has begun.
    pub stop_at_next: bool,
}

impl TrainMotion {
    pub fn max_speed(&self) -> f32 {
        if self.shinkansen == Some(true) {
            MAX_SPEED * 2.
        } else {
            MAX_SPEED
        }
    }
}

pub fn braking_distance(speed: f32) -> f32 {
    speed * speed / (2. * DECELERATION)
}

/// An exact accelerate/cruise/brake profile for a single rail leg.
/// Distances are in map units and times in simulation seconds.
pub(crate) struct Profile {
    max_speed: f32,
    initial: f32,
    peak: f32,
    accelerate: f32,
    cruise: f32,
    brake: f32,
    distance: f32,
    stop: bool,
}

#[derive(Debug)]
pub(crate) struct Advance {
    pub distance: f32,
    pub speed: f32,
    pub elapsed: f32,
}

impl Profile {
    pub fn new(distance: f32, speed: f32, stop: bool) -> Self {
        Self::with_speed(distance, speed, stop, MAX_SPEED)
    }
    pub fn with_speed(distance: f32, speed: f32, stop: bool, max_speed: f32) -> Self {
        let distance = distance.max(0.);
        let initial = speed.clamp(0., max_speed);
        // A last-instant edit or withdrawal can request an unavoidable stop
        // inside the braking envelope. Keep the occupied leg and stop at its
        // endpoint; ordinary approaches never need this emergency correction.
        let initial = if stop {
            initial.min((2. * DECELERATION * distance).sqrt())
        } else {
            initial
        };
        let peak = if stop {
            ((2. * ACCELERATION * DECELERATION * distance + DECELERATION * initial * initial)
                / (ACCELERATION + DECELERATION))
                .sqrt()
                .min(max_speed)
        } else {
            (initial * initial + 2. * ACCELERATION * distance)
                .sqrt()
                .min(max_speed)
        };
        let accelerate = ((peak - initial) / ACCELERATION).max(0.);
        let brake = if stop { peak / DECELERATION } else { 0. };
        let accelerated = (initial + peak) * accelerate * 0.5;
        let braked = peak * brake * 0.5;
        let cruise = if peak > 0. {
            ((distance - accelerated - braked) / peak).max(0.)
        } else {
            0.
        };
        Self {
            max_speed,
            initial,
            peak,
            accelerate,
            cruise,
            brake,
            distance,
            stop,
        }
    }

    pub fn duration(&self) -> f32 {
        self.accelerate + self.cruise + self.brake
    }

    pub fn advance(&self, seconds: f32) -> Advance {
        let elapsed = seconds.max(0.).min(self.duration());
        if elapsed >= self.duration() {
            return Advance {
                distance: self.distance,
                speed: if self.stop { 0. } else { self.peak },
                elapsed,
            };
        }
        let a = elapsed.min(self.accelerate);
        let c = (elapsed - a).min(self.cruise);
        let b = (elapsed - a - c).max(0.);
        Advance {
            distance: (self.initial * a
                + ACCELERATION * a * a * 0.5
                + self.peak * c
                + self.peak * b
                - DECELERATION * b * b * 0.5)
                .min(self.distance),
            speed: if b > 0. {
                self.peak - DECELERATION * b
            } else {
                self.initial + ACCELERATION * a
            }
            .clamp(0., self.max_speed),
            elapsed,
        }
    }

    pub fn time_to_distance(&self, distance: f32) -> f32 {
        let distance = distance.clamp(0., self.distance);
        let accelerated = (self.initial + self.peak) * self.accelerate * 0.5;
        if distance <= accelerated {
            return ((self.initial * self.initial + 2. * ACCELERATION * distance).sqrt()
                - self.initial)
                / ACCELERATION;
        }
        let cruised = self.peak * self.cruise;
        if distance <= accelerated + cruised {
            return self.accelerate + (distance - accelerated) / self.peak;
        }
        self.accelerate
            + self.cruise
            + (self.peak
                - (self.peak * self.peak - 2. * DECELERATION * (distance - accelerated - cruised))
                    .max(0.)
                    .sqrt())
                / DECELERATION
    }
}

pub(crate) fn travel_time(distance: f32, speed: f32) -> f32 {
    Profile::new(distance, speed, true).duration()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_legs_accelerate_cruise_and_brake_without_exceeding_limits() {
        let profile = Profile::new(130., 0., true);
        let a = profile.advance(0.5);
        assert!((a.speed - 32.5).abs() < 0.0001);
        assert!((a.distance - 8.125).abs() < 0.0001);
        assert!((profile.duration() - 2.75).abs() < 0.0001);
        let b = profile.advance(2.5);
        assert!((b.speed - 32.5).abs() < 0.0001);
        assert!((b.distance - 125.9375).abs() < 0.0001);
        let end = profile.advance(10.);
        assert_eq!(end.elapsed, profile.duration());
        assert_eq!((end.distance, end.speed), (130., 0.));
    }

    #[test]
    fn short_legs_brake_before_reaching_cruise_and_empty_legs_keep_their_speed() {
        let short = Profile::new(10., 0., true);
        assert!(short.peak < MAX_SPEED);
        assert_eq!(short.advance(short.duration()).speed, 0.);
        let pass = Profile::new(10., MAX_SPEED, false).advance(1.);
        assert_eq!(pass.speed, MAX_SPEED);
        assert!((pass.elapsed - 10. / MAX_SPEED).abs() < 0.0001);
    }

    #[test]
    fn split_updates_and_inverse_distances_match_the_full_profile() {
        for distance in [0., 1., 10., 130., 1000.] {
            let profile = Profile::new(distance, 0., true);
            for fraction in [0., 0.1, 0.5, 0.9, 1.] {
                let target = distance * fraction;
                let elapsed = profile.time_to_distance(target);
                assert!((profile.advance(elapsed).distance - target).abs() < 0.001);
            }
            let mut remaining = distance;
            let mut speed = 0.;
            let mut elapsed = 0.;
            while remaining > 0.0001 {
                let step = Profile::new(remaining, speed, true).advance(1. / 60.);
                remaining -= step.distance;
                speed = step.speed;
                elapsed += step.elapsed;
                assert!(elapsed < 100.);
            }
            assert!((elapsed - profile.duration()).abs() < 0.001);
        }
    }
}

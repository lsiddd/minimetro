//! One-dimensional train kinematics, shared by movement and journey forecasts.
use bevy::prelude::*;

pub const MAX_SPEED: f32 = 65.;
pub const ACCELERATION: f32 = 27.5;
pub const DECELERATION: f32 = 55.;

/// Shipped default profile converted by a single spatial factor (130 → 65).
/// Times and the ratios between vehicle classes are unchanged by this conversion.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum VehicleKind {
    #[default]
    Locomotive,
    Shinkansen,
    Tram,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VehicleDefinition {
    pub capacity: usize,
    pub max_speed: f32,
    pub acceleration: f32,
    pub deceleration: f32,
}
impl VehicleKind {
    pub const fn definition(self) -> VehicleDefinition {
        let (max_speed, acceleration, deceleration) = match self {
            Self::Locomotive => (65., 27.5, 55.),
            Self::Shinkansen => (275., 55., 150.),
            Self::Tram => (40., 100., 150.),
        };
        VehicleDefinition {
            capacity: 6,
            max_speed,
            acceleration,
            deceleration,
        }
    }
}
impl VehicleDefinition {
    pub fn braking_distance(self, speed: f32) -> f32 {
        speed * speed / (2. * self.deceleration)
    }
}

#[derive(Component, Debug, Default, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct TrainMotion {
    pub speed: f32,
    pub shinkansen: Option<bool>,
    /// An explicit vehicle profile overrides the class assigned from fleet stock.
    pub kind: Option<VehicleKind>,
    /// A service decision is retained once braking for this station has begun.
    pub stop_at_next: bool,
    /// A drop away from the logical origin must leave its initial passenger cycle
    /// before it can move or offer service at its geometric position.
    #[serde(default)]
    pub placement_departure_pending: bool,
}

impl TrainMotion {
    pub fn kind(&self) -> VehicleKind {
        self.kind.unwrap_or(if self.shinkansen == Some(true) {
            VehicleKind::Shinkansen
        } else {
            VehicleKind::Locomotive
        })
    }
    pub fn definition(&self) -> VehicleDefinition {
        self.kind().definition()
    }
    pub fn max_speed(&self) -> f32 {
        self.definition().max_speed
    }

    /// Travel time to a platform under free running, without dwell or traffic.
    pub fn approach_seconds(&self, remaining: f32) -> f32 {
        Profile::with_vehicle(remaining, self.speed, true, self.definition()).duration()
    }
}

pub fn braking_distance(speed: f32) -> f32 {
    VehicleKind::Locomotive.definition().braking_distance(speed)
}

/// An exact accelerate/cruise/brake profile for a single rail leg.
/// Distances are in map units and times in simulation seconds.
pub(crate) struct Profile {
    vehicle: VehicleDefinition,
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
        Self::with_vehicle(
            distance,
            speed,
            stop,
            VehicleDefinition {
                max_speed,
                ..VehicleKind::Locomotive.definition()
            },
        )
    }
    pub fn with_vehicle(distance: f32, speed: f32, stop: bool, vehicle: VehicleDefinition) -> Self {
        let max_speed = vehicle.max_speed;
        let acceleration = vehicle.acceleration;
        let deceleration = vehicle.deceleration;
        let distance = distance.max(0.);
        let initial = speed.clamp(0., max_speed);
        // A last-instant edit or withdrawal can request an unavoidable stop
        // inside the braking envelope. Keep the occupied leg and stop at its
        // endpoint; ordinary approaches never need this emergency correction.
        let initial = if stop {
            initial.min((2. * deceleration * distance).sqrt())
        } else {
            initial
        };
        let peak = if stop {
            ((2. * acceleration * deceleration * distance + deceleration * initial * initial)
                / (acceleration + deceleration))
                .sqrt()
                .min(max_speed)
        } else {
            (initial * initial + 2. * acceleration * distance)
                .sqrt()
                .min(max_speed)
        };
        let accelerate = ((peak - initial) / acceleration).max(0.);
        let brake = if stop { peak / deceleration } else { 0. };
        let accelerated = (initial + peak) * accelerate * 0.5;
        let braked = peak * brake * 0.5;
        let cruise = if peak > 0. {
            ((distance - accelerated - braked) / peak).max(0.)
        } else {
            0.
        };
        Self {
            vehicle,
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
                + self.vehicle.acceleration * a * a * 0.5
                + self.peak * c
                + self.peak * b
                - self.vehicle.deceleration * b * b * 0.5)
                .min(self.distance),
            speed: if b > 0. {
                self.peak - self.vehicle.deceleration * b
            } else {
                self.initial + self.vehicle.acceleration * a
            }
            .clamp(0., self.vehicle.max_speed),
            elapsed,
        }
    }

    pub fn time_to_distance(&self, distance: f32) -> f32 {
        let distance = distance.clamp(0., self.distance);
        let accelerated = (self.initial + self.peak) * self.accelerate * 0.5;
        if distance <= accelerated {
            return ((self.initial * self.initial + 2. * self.vehicle.acceleration * distance)
                .sqrt()
                - self.initial)
                / self.vehicle.acceleration;
        }
        let cruised = self.peak * self.cruise;
        if distance <= accelerated + cruised {
            return self.accelerate + (distance - accelerated) / self.peak;
        }
        self.accelerate
            + self.cruise
            + (self.peak
                - (self.peak * self.peak
                    - 2. * self.vehicle.deceleration * (distance - accelerated - cruised))
                    .max(0.)
                    .sqrt())
                / self.vehicle.deceleration
    }
}

pub(crate) fn travel_time(distance: f32, speed: f32) -> f32 {
    Profile::new(distance, speed, true).duration()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_vehicle_profiles_preserve_shipped_timing_and_class_ratios() {
        let normal = VehicleKind::Locomotive.definition();
        let express = VehicleKind::Shinkansen.definition();
        assert!((normal.max_speed / normal.acceleration - 130. / 55.).abs() < 1e-6);
        assert!((express.max_speed / normal.max_speed - 550. / 130.).abs() < 1e-6);
        assert_eq!(express.acceleration / normal.acceleration, 2.);
        for kind in [
            VehicleKind::Locomotive,
            VehicleKind::Shinkansen,
            VehicleKind::Tram,
        ] {
            let definition = kind.definition();
            let profile = Profile::with_vehicle(1000., 0., true, definition);
            let mut distance = 1000.;
            let mut speed = 0.;
            let mut elapsed = 0.;
            while distance > 0.0001 {
                let step =
                    Profile::with_vehicle(distance, speed, true, definition).advance(1. / 60.);
                distance -= step.distance;
                elapsed += step.elapsed;
                speed = step.speed;
                assert!(speed <= definition.max_speed);
            }
            assert!((elapsed - profile.duration()).abs() < 0.002);
        }
    }

    #[test]
    fn long_legs_accelerate_cruise_and_brake_without_exceeding_limits() {
        let profile = Profile::new(130., 0., true);
        let a = profile.advance(0.5);
        assert!((a.speed - ACCELERATION * 0.5).abs() < 0.0001);
        assert!((a.distance - ACCELERATION * 0.125).abs() < 0.0001);
        assert!(
            (profile.duration()
                - (130. / MAX_SPEED
                    + MAX_SPEED / (2. * ACCELERATION)
                    + MAX_SPEED / (2. * DECELERATION)))
                .abs()
                < 0.0001
        );
        let b = profile.advance(profile.duration() - 0.5);
        assert!((b.speed - DECELERATION * 0.5).abs() < 0.0001);
        assert!((b.distance - (130. - DECELERATION * 0.125)).abs() < 0.0001);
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

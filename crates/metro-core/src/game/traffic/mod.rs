//! Directional train following along route distance, including station boundaries.
use crate::game::{
    fleet::{CARRIAGE_SPACING, RollingStock},
    network::Network,
    simulation::{RailLeg, Train, next_stop},
};
use bevy::prelude::*;
use std::collections::HashMap;
/// 26-unit bodies plus an eight-unit visible gap.
pub const HEADWAY: f32 = 34.;
#[derive(Clone, Debug)]
pub struct VehiclePosition {
    pub entity: Entity,
    pub line: usize,
    pub track_revision: u64,
    pub direction: i8,
    pub from: Entity,
    pub to: Entity,
    pub distance: f32,
    pub length: f32,
    pub carriages: usize,
}
impl VehiclePosition {
    pub fn new(entity: Entity, train: &Train, leg: &RailLeg, stock: &RollingStock) -> Self {
        Self {
            entity,
            line: train.line,
            track_revision: train.track_revision,
            direction: train.direction,
            from: leg.from,
            to: leg.to,
            distance: train.distance,
            length: leg.path.length(),
            carriages: stock.carriages,
        }
    }
}
#[derive(Default)]
pub struct RouteLengths(HashMap<(usize, Entity, Entity), f32>);
impl RouteLengths {
    pub fn clear(&mut self) {
        self.0.clear();
    }
    pub(crate) fn length(
        &mut self,
        network: &Network,
        line: usize,
        from: Entity,
        to: Entity,
        position: &impl Fn(Entity) -> Option<Vec2>,
    ) -> Option<f32> {
        if let Some(length) = self.0.get(&(line, from, to)) {
            return Some(*length);
        }
        let length =
            crate::game::tracks::TrackLayout::new(network, position).length_for(line, from, to)?;
        self.0.insert((line, from, to), length);
        self.0.insert((line, to, from), length);
        Some(length)
    }
}
#[derive(Default)]
pub struct TrafficFrame(pub Vec<VehiclePosition>);
impl TrafficFrame {
    pub(crate) fn shares_lane(&self) -> bool {
        self.0.iter().enumerate().any(|(i, train)| {
            self.0[..i]
                .iter()
                .any(|other| other.line == train.line && other.direction == train.direction)
        })
    }

    /// Freeze occupancy for one fixed tick so entity iteration order cannot cause overtaking.
    pub fn allowance(
        &self,
        follower: &VehiclePosition,
        network: &Network,
        lengths: &mut RouteLengths,
        position: impl Fn(Entity) -> Option<Vec2>,
        max_advance: f32,
    ) -> f32 {
        let mut available = f32::INFINITY;
        for leader in &self.0 {
            if leader.entity == follower.entity
                || leader.line != follower.line
                || leader.direction != follower.direction
            {
                continue;
            }
            let clearance = HEADWAY + leader.carriages as f32 * CARRIAGE_SPACING;
            if let Some(distance) = distance_ahead(
                follower,
                leader,
                network,
                lengths,
                &position,
                max_advance + clearance,
            ) {
                available = available.min((distance - clearance).max(0.));
            }
        }
        available
    }
}
pub(crate) fn distance_ahead(
    follower: &VehiclePosition,
    leader: &VehiclePosition,
    network: &Network,
    lengths: &mut RouteLengths,
    position: &impl Fn(Entity) -> Option<Vec2>,
    horizon: f32,
) -> Option<f32> {
    if follower.from == leader.from
        && follower.to == leader.to
        && follower.track_revision == leader.track_revision
    {
        let delta = leader.distance - follower.distance;
        if delta > 0.001
            || (delta.abs() <= 0.001 && leader.entity.to_bits() < follower.entity.to_bits())
        {
            return Some(delta.max(0.));
        }
        // At an exact tie only one vehicle owns the departure slot, also on loops.
        if delta.abs() <= 0.001 {
            return None;
        }
    }
    let line = network.lines.get(follower.line)?;
    if follower.track_revision < network.generations[follower.line]
        || !network.retains_link(leader.line, leader.from, leader.to, leader.track_revision)
    {
        return None;
    }
    let mut direction = follower.direction;
    let mut current = follower.to;
    let mut distance = (follower.length - follower.distance).max(0.);
    for _ in 0..line.stops.len() {
        if distance > horizon {
            return None;
        }
        let next = next_stop(line, current, &mut direction)?;
        // Opposing traffic runs independently after the terminal turnaround.
        if direction != follower.direction {
            return None;
        }
        if leader.from == current && leader.to == next {
            return Some(distance + leader.distance);
        }
        distance += lengths.length(network, follower.line, current, next, position)?;
        current = next;
    }
    None
}

#[cfg(test)]
mod tests;

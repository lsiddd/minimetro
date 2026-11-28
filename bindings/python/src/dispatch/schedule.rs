//! Trainable timing of service attempts and optional equipment in the same plan.
use metro_sim::application::agent::PublicObservation;
use metro_sim::game::commands::{ActionPlan, GameCommand};
use metro_sim::game::stations::Shape;
use std::collections::HashSet;

pub(super) const WEIGHTS: usize = 26;

pub(super) struct Schedule {
    weights: [f32; WEIGHTS],
    last_attempt: Option<u64>,
    last_pickup: Option<u64>,
    failed: bool,
    proposal: Option<(u64, bool)>,
}

fn dot(weights: &[f32], features: &[f32]) -> f32 {
    weights.iter().zip(features).map(|(&w, &x)| w * x).sum()
}

impl Schedule {
    pub(super) fn new(weights: &[f64]) -> Option<Self> {
        let input: &[f64; WEIGHTS] = weights.try_into().ok()?;
        Some(Self {
            weights: input.map(|w| w as f32),
            last_attempt: None,
            last_pickup: None,
            failed: false,
            proposal: None,
        })
    }

    pub(super) fn service_due(&mut self, o: &PublicObservation) -> bool {
        let (mut first, mut second, mut origin) = (0., 0., None);
        let mut crowded = 0.;
        let mut largest = 0f32;
        for s in &o.stations {
            if s.pressure > first {
                second = first;
                first = s.pressure;
                origin = Some(s.id);
            } else if s.pressure > second {
                second = s.pressure;
            }
            crowded += f32::from(s.pressure > 0.55);
            largest = largest.max(s.queue.len() as f32);
        }
        let age = self
            .last_attempt
            .map_or(u64::MAX, |t| o.tick.saturating_sub(t));
        let value = dot(
            &self.weights[..10],
            &[
                1.,
                first,
                first * first,
                second,
                (first - second) * f32::from(origin != self.last_pickup),
                crowded / 3.,
                largest / 8.,
                o.trains.len() as f32 / 7.,
                f32::from(self.failed),
                f32::from(o.stock.locomotives > 0),
            ],
        );
        let due = age >= 180 || age as f32 / 60. - 1. + value >= 0. || !o.upgrade_offers.is_empty();
        // A discarded proposal will be replaced at the next observation without advancing the clock.
        self.proposal = Some((o.tick, due));
        due
    }

    pub(super) fn feedback(&mut self, tick: u64, plan: &ActionPlan, accepted: bool) {
        if let Some((pending_tick, true)) = self.proposal.take()
            && pending_tick == tick
        {
            self.last_attempt = Some(tick);
            self.failed = !accepted;
        }
        if accepted {
            for action in &plan.actions {
                if let GameCommand::DeployTrainAt { to, .. } | GameCommand::MoveTrainTo { to, .. } =
                    action
                {
                    self.last_pickup = Some(*to);
                }
            }
        }
    }

    pub(super) fn equipment(
        &self,
        o: &PublicObservation,
        base: ActionPlan,
        refused: &HashSet<String>,
    ) -> ActionPlan {
        if !o.upgrade_offers.is_empty()
            || base.actions.iter().any(|a| {
                matches!(
                    a,
                    GameCommand::InstallInterchange { .. } | GameCommand::AttachCarriage { .. }
                )
            })
        {
            return base;
        }
        let mut best = 0.;
        let mut supplement = None;
        if o.stock.interchanges > 0 {
            for s in &o.stations {
                if s.interchange {
                    continue;
                }
                let unserved = !o
                    .lines
                    .iter()
                    .any(|l| l.stops.contains(&s.id) && o.trains.iter().any(|t| t.line == l.index));
                let q = s.queue.len() as f32;
                let urgency = 1. / (1.05 - s.pressure.min(1.)) - 1. / 1.05;
                let value = dot(
                    &self.weights[10..18],
                    &[
                        1.,
                        s.pressure,
                        urgency,
                        q / 8.,
                        f32::from(unserved) * s.pressure,
                        o.stock.interchanges as f32 / 3.,
                        f32::from(s.shape == Shape::Circle),
                        urgency * ((q - 6.).max(0.) / 6.),
                    ],
                );
                if value > best {
                    best = value;
                    supplement = Some(GameCommand::InstallInterchange { station: s.id });
                }
            }
        }
        if o.stock.carriages > 0 {
            for line in &o.lines {
                let assigned = base.actions.iter().any(|a| matches!(a,
                    GameCommand::DeployTrainAt { line: l, .. } | GameCommand::DeployTrain { line: l } if *l == line.index));
                let mut fleet = o.trains.iter().filter(|t| t.line == line.index).peekable();
                if !assigned && fleet.peek().is_none() {
                    continue;
                }
                let mut riders = 0usize;
                let mut cars = 0usize;
                for t in fleet {
                    riders += t.passengers.iter().map(Vec::len).sum::<usize>();
                    cars += t.carriages;
                }
                let mut demand = 0f32;
                let mut urgency = 0f32;
                for s in &o.stations {
                    if line.stops.contains(&s.id) {
                        demand = demand.max(s.queue.len() as f32);
                        urgency = urgency.max(s.pressure);
                    }
                }
                let value = dot(
                    &self.weights[18..25],
                    &[
                        1.,
                        demand / 6.,
                        urgency,
                        riders as f32 / 8.,
                        cars as f32 / 3.,
                        f32::from(assigned),
                        o.stock.carriages as f32 / 3.,
                    ],
                );
                if value > best {
                    best = value;
                    supplement = Some(GameCommand::AttachCarriage { line: line.index });
                }
            }
        }
        let Some(extra) = supplement else {
            return base;
        };
        let alone = matches!(extra, GameCommand::InstallInterchange { .. })
            && self.failed
            && self.weights[25] > 0.;
        let mut actions = if alone || matches!(base.actions.first(), Some(GameCommand::Wait) | None)
        {
            Vec::new()
        } else {
            base.actions.clone()
        };
        actions.push(extra);
        let combined = ActionPlan { actions };
        if !refused.is_empty() && refused.contains(&serde_json::to_string(&combined).unwrap()) {
            base
        } else {
            combined
        }
    }
}

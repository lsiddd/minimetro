//! Post-game replay checks. No private simulator information reaches the policy.
use super::Simulator;
use crate::game::{
    commands::ActionPlan,
    motion::TrainMotion,
    network::Network,
    passengers::{
        Onboard, PassengerEventKind, PassengerServiceEvent, PassengerStats, StationQueue,
    },
    simulation::{RailLeg, RetiringTrain, Train},
    transfers::PendingTransfer,
};
use bevy::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
pub struct ReplayStep {
    pub plan: ActionPlan,
    pub accepted: bool,
    pub tick: u64,
    pub score: u64,
}
#[derive(Deserialize)]
pub struct LondonReplay {
    pub seed: u64,
    pub interval: u64,
    pub steps: Vec<ReplayStep>,
}
#[derive(Debug, Default, Resource, Serialize)]
pub struct ServiceAudit {
    pub seed: u64,
    pub rules_version: u32,
    pub ticks: u64,
    pub decisions: usize,
    pub terminal: bool,
    pub score: u64,
    pub generated: u64,
    pub boarded: u64,
    pub delivered: u64,
    pub transferred: u64,
    pub boarded_off_active_edge: u64,
    pub boarded_off_service_rail: u64,
    pub boarded_at_wrong_origin: u64,
    pub boarded_during_withdrawal: u64,
    pub boarded_while_placement_pending: u64,
    pub passenger_balance_failures: u64,
    pub score_event_failures: u64,
}
impl ServiceAudit {
    pub fn valid(&self) -> bool {
        self.terminal
            && self.score == self.delivered
            && self.boarded_off_active_edge == 0
            && self.boarded_off_service_rail == 0
            && self.boarded_at_wrong_origin == 0
            && self.boarded_during_withdrawal == 0
            && self.boarded_while_placement_pending == 0
            && self.passenger_balance_failures == 0
            && self.score_event_failures == 0
    }
}
#[allow(clippy::type_complexity)]
fn after_tick(
    mut a: ResMut<ServiceAudit>,
    net: Res<Network>,
    stats: Res<PassengerStats>,
    trains: Query<(
        &Train,
        &RailLeg,
        &TrainMotion,
        Has<RetiringTrain>,
        Option<&PendingTransfer>,
    )>,
    queues: Query<&StationQueue>,
    onboard: Query<&Onboard>,
    mut events: MessageReader<PassengerServiceEvent>,
) {
    a.ticks += 1;
    for e in events.read() {
        match e.kind {
            PassengerEventKind::Delivered => a.delivered += 1,
            PassengerEventKind::Transferred => a.transferred += 1,
            PassengerEventKind::Boarded => {
                a.boarded += 1;
                let train = trains.get(e.train).ok();
                let active = train.is_some_and(|(_, leg, ..)| {
                    net.lines.get(e.line).is_some_and(|line| {
                        line.connections().any(|(x, y)| {
                            (x, y) == (leg.from, leg.to) || (y, x) == (leg.from, leg.to)
                        })
                    })
                });
                let serves = train
                    .is_some_and(|(tr, leg, ..)| tr.line == e.line && tr.serves_leg(&net, leg));
                a.boarded_off_active_edge += u64::from(!active);
                a.boarded_off_service_rail += u64::from(!serves);
                a.boarded_at_wrong_origin +=
                    u64::from(!train.is_some_and(|(_, leg, ..)| leg.from == e.station));
                a.boarded_during_withdrawal +=
                    u64::from(train.is_some_and(|(_, _, _, retiring, p)| {
                        retiring || matches!(p, Some(PendingTransfer::Locomotive(..)))
                    }));
                a.boarded_while_placement_pending +=
                    u64::from(train.is_some_and(|(_, _, m, ..)| m.placement_departure_pending));
            }
        }
    }
    let waiting = queues
        .iter()
        .map(|q| q.passengers.len() as u64)
        .sum::<u64>();
    let riding = onboard
        .iter()
        .map(|q| q.passengers.len() as u64)
        .sum::<u64>();
    a.passenger_balance_failures +=
        u64::from(waiting + riding + stats.delivered != stats.generated);
    a.score_event_failures += u64::from(stats.delivered != a.delivered);
    a.generated = stats.generated;
}
/// Replay the public command transcript in a fresh city. Refuse incomplete, divergent
/// or padded transcripts. Only a terminal report leaves this interface.
pub fn audit_london_episode(replay: LondonReplay) -> Result<ServiceAudit, String> {
    if !(1..=1_000_000).contains(&replay.interval) {
        return Err("invalid decision interval".into());
    }
    let mut sim = Simulator::new(replay.seed);
    sim.app
        .init_resource::<ServiceAudit>()
        .add_systems(Last, after_tick);
    let mut obs = sim.observe();
    for (index, step) in replay.steps.iter().enumerate() {
        if obs.terminal {
            return Err(format!("extra command at {index}"));
        }
        if sim.apply_plan(&step.plan).accepted != step.accepted {
            return Err(format!("command outcome diverged at {index}"));
        }
        obs = sim.advance_ticks(replay.interval).observation;
        if (obs.tick, obs.score) != (step.tick, step.score) {
            return Err(format!("public score or tick diverged at {index}"));
        }
    }
    if !obs.terminal {
        return Err("transcript stopped before overcrowding".into());
    }
    let mut a = sim
        .app
        .world_mut()
        .remove_resource::<ServiceAudit>()
        .unwrap();
    if a.ticks != obs.tick {
        return Err("audit did not examine every game tick".into());
    }
    a.seed = replay.seed;
    a.terminal = obs.terminal;
    a.score = obs.score;
    a.rules_version = obs.rules_version;
    a.decisions = replay.steps.len();
    Ok(a)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::commands::GameCommand;
    #[test]
    fn incomplete_or_divergent_transcripts_cannot_pass_audit() {
        let run = |steps| {
            audit_london_episode(LondonReplay {
                seed: 42,
                interval: 60,
                steps,
            })
        };
        assert!(run(vec![]).unwrap_err().contains("before overcrowding"));
        let fake = ReplayStep {
            plan: ActionPlan {
                actions: vec![GameCommand::Wait],
            },
            accepted: true,
            tick: 60,
            score: 100,
        };
        assert!(run(vec![fake]).unwrap_err().contains("diverged"));
    }
    #[test]
    fn a_boarding_injected_on_a_removed_rail_is_detected_at_the_platform() {
        use crate::game::{modes::GameMode, network::Line, passengers::Passenger, stations::Shape};
        use bevy::ecs::system::RunSystemOnce;
        let mut sim = Simulator::new(42);
        let obs = sim.observe();
        let a = obs.stations[0].id;
        let b = obs.stations[1].id;
        assert!(
            sim.apply_plan(&ActionPlan {
                actions: vec![
                    GameCommand::SetLine {
                        line: 0,
                        stops: vec![a, b],
                        closed: false
                    },
                    GameCommand::DeployTrainAt {
                        line: 0,
                        from: a,
                        to: b,
                        fraction: 1.
                    }
                ]
            })
            .accepted
        );
        let w = sim.app.world_mut();
        w.init_resource::<ServiceAudit>();
        let (train, leg) = w.query::<(Entity, &RailLeg)>().single(w).unwrap();
        let station = leg.to;
        w.resource_mut::<Network>()
            .replace_line(0, Line::default(), GameMode::Normal);
        w.write_message(PassengerServiceEvent {
            train,
            line: 0,
            station,
            passenger: Passenger::new(Shape::Circle),
            kind: PassengerEventKind::Boarded,
            at: 0.,
        });
        w.run_system_once(after_tick).unwrap();
        let a = w.resource::<ServiceAudit>();
        assert_eq!(a.boarded, 1);
        assert_eq!(a.boarded_off_active_edge, 1);
        assert_eq!(a.boarded_off_service_rail, 1);
        assert_eq!(a.boarded_at_wrong_origin, 1);
        assert_eq!(a.boarded_while_placement_pending, 1);
    }

    #[test]
    fn irregular_boarding_prevents_certification_even_with_matching_score() {
        let mut a = ServiceAudit {
            terminal: true,
            score: 54,
            delivered: 54,
            ..default()
        };
        assert!(a.valid());
        a.boarded_off_service_rail = 1;
        assert!(!a.valid());
    }
}

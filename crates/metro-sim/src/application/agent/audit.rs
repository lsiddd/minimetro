//! Post-game replay checks. No private simulator information reaches the policy.
use super::{PublicStation, Simulator};
use crate::game::{
    commands::{ActionPlan, GameCommand, ObjectId},
    fleet::{Fleet, RollingStock, StockReservations},
    motion::TrainMotion,
    network::Network,
    passengers::{
        Onboard, PassengerEventKind, PassengerServiceEvent, PassengerStats, StationQueue,
    },
    progression::{Upgrade, WeeklyProgress},
    simulation::{RailLeg, RetiringTrain, Train},
    state::GameResult,
    stations::{Shape, Station},
    transfers::PendingTransfer,
};
use bevy::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
pub struct ReplayStep {
    /// Requested clock budget. Older transcripts use the fixed episode interval.
    #[serde(default)]
    pub advance: Option<u64>,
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
    pub accepted_stock_placements: u64,
    pub locomotive_returns: u64,
    pub max_owned_locomotives: usize,
    pub max_simultaneous_locomotives: usize,
    pub fleet_limit_failures: u64,
    pub fleet_grant_failures: u64,
    pub return_away_from_platform: u64,
    pub return_with_passengers: u64,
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
            && self.fleet_limit_failures == 0
            && self.fleet_grant_failures == 0
            && self.return_away_from_platform == 0
            && self.return_with_passengers == 0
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
// These observers exist only in the independent replay. A transfer that keeps its
// physical entity may change its line without returning a locomotive to stock.
fn before_return(
    on: On<Remove<Train>>,
    report: Option<ResMut<ServiceAudit>>,
    trains: Query<(&Train, &RailLeg, &TrainMotion, &Onboard)>,
) {
    let Some(mut a) = report else { return };
    a.locomotive_returns += 1;
    let Ok((tr, leg, motion, onboard)) = trains.get(on.entity) else {
        a.return_away_from_platform += 1;
        return;
    };
    let at_platform = motion.speed <= 0.001
        && !motion.placement_departure_pending
        && (tr.distance <= 0.001 || tr.distance >= leg.path.length());
    a.return_away_from_platform += u64::from(!at_platform);
    a.return_with_passengers += u64::from(!onboard.passengers.is_empty());
}

fn check_fleet(
    mut a: ResMut<ServiceAudit>,
    fleet: Res<Fleet>,
    held: Res<StockReservations>,
    weekly: Res<WeeklyProgress>,
    trains: Query<&RollingStock, With<Train>>,
) {
    let in_use = trains.iter().count();
    let cars: usize = trains.iter().map(|stock| stock.carriages).sum();
    a.max_owned_locomotives = a.max_owned_locomotives.max(fleet.locomotives);
    a.max_simultaneous_locomotives = a.max_simultaneous_locomotives.max(in_use);
    a.fleet_limit_failures += u64::from(
        in_use + held.locomotives > fleet.locomotives || cars + held.carriages > fleet.carriages,
    );
    // A fresh London Normal city starts with three locomotives, zero carriages
    // and receives a locomotive at the end of every week. Equipment choices are
    // a second, independent source of stock.
    let granted = 3
        + weekly.week.saturating_sub(1) as usize
        + 2 * weekly.chosen[Upgrade::Locomotives.index()]
        + weekly.chosen[Upgrade::Shinkansen.index()];
    a.fleet_grant_failures += u64::from(
        fleet.locomotives != granted || fleet.carriages != weekly.chosen[Upgrade::Carriage.index()],
    );
}

/// Information from the defeat event, available to offline replay after game over.
#[derive(Debug, Serialize)]
pub struct OvercrowdedStation {
    pub id: u64,
    pub shape: Shape,
    pub waiting: usize,
    pub capacity: usize,
    pub visible_at_game_over: bool,
}

/// Replay the public command transcript in a fresh city. Refuse incomplete, divergent
/// or padded transcripts. Only a terminal report leaves this interface.
pub fn audit_london_episode(replay: LondonReplay) -> Result<ServiceAudit, String> {
    audit_london_ending(replay).map(|(audit, _)| audit)
}

pub fn audit_london_ending(
    replay: LondonReplay,
) -> Result<(ServiceAudit, OvercrowdedStation), String> {
    if !(1..=1_000_000).contains(&replay.interval) {
        return Err("invalid decision interval".into());
    }
    let mut sim = Simulator::new(replay.seed);
    sim.app
        .init_resource::<ServiceAudit>()
        .add_observer(before_return)
        .add_systems(Last, (after_tick, check_fleet));
    let mut obs = sim.observe();
    let timed = replay.steps.first().is_some_and(|s| s.advance.is_some());
    let mut edits = 0;
    for (index, step) in replay.steps.iter().enumerate() {
        if timed != step.advance.is_some() {
            return Err(format!("clock mode changed at {index}"));
        }
        if obs.terminal {
            return Err(format!("extra command at {index}"));
        }
        if sim.apply_plan(&step.plan).accepted != step.accepted {
            return Err(format!("command outcome diverged at {index}"));
        }
        if step.accepted {
            let deployments = step
                .plan
                .actions
                .iter()
                .filter(|cmd| {
                    matches!(
                        cmd,
                        GameCommand::DeployTrain { .. } | GameCommand::DeployTrainAt { .. }
                    )
                })
                .count();
            sim.app
                .world_mut()
                .resource_mut::<ServiceAudit>()
                .accepted_stock_placements += deployments as u64;
        }
        obs = if let Some(ticks) = step.advance {
            match step.plan.actions.as_slice() {
                [GameCommand::Wait] if matches!(ticks, 25 | 75 | 200) => edits = 0,
                [GameCommand::ChooseUpgrade { .. }]
                    if ticks == 0 && !obs.upgrade_offers.is_empty() => {}
                [cmd]
                    if ticks == 0
                        && edits < 4
                        && !matches!(
                            cmd,
                            GameCommand::Wait | GameCommand::ChooseUpgrade { .. }
                        ) =>
                {
                    edits = if step.accepted { edits + 1 } else { 4 };
                }
                _ => return Err(format!("invalid action or pause budget at {index}")),
            }
            sim.advance_until_event(ticks)
        } else {
            sim.advance_ticks(replay.interval)
        }
        .observation;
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

    let station = defeat_station(sim.app.world(), &obs.stations)?;
    Ok((a, station))
}

fn defeat_station(world: &World, visible: &[PublicStation]) -> Result<OvercrowdedStation, String> {
    let failed = world
        .resource::<GameResult>()
        .station
        .ok_or("missing defeat station")?;
    let id = world
        .get::<ObjectId>(failed)
        .ok_or("missing public station ID")?
        .0;
    let shape = world.get::<Station>(failed).ok_or("missing station")?.shape;
    let queue = world
        .get::<StationQueue>(failed)
        .ok_or("missing station queue")?;
    Ok(OvercrowdedStation {
        id,
        shape,
        waiting: queue.passengers.len(),
        capacity: queue.capacity,
        visible_at_game_over: visible.iter().any(|s| s.id == id),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn defeat_station_uses_the_recorded_loss_when_two_visible_rings_look_full() {
        let mut sim = Simulator::new(42);
        let mut visible = sim.observe().stations;
        for station in &mut visible {
            station.pressure = 1.0;
        }
        let selected = &visible[1];
        let world = sim.app.world_mut();
        let failed = world
            .query::<(Entity, &ObjectId)>()
            .iter(world)
            .find(|(_, id)| id.0 == selected.id)
            .unwrap()
            .0;
        assert!(defeat_station(world, &visible).is_err());
        world.resource_mut::<GameResult>().station = Some(failed);
        let station = defeat_station(world, &visible).unwrap();
        assert_eq!(station.id, selected.id);
        assert_eq!(station.shape, selected.shape);
        assert_eq!(
            station.capacity,
            world.get::<StationQueue>(failed).unwrap().capacity
        );
        assert!(station.visible_at_game_over);
        assert!(
            !defeat_station(world, &visible[..1])
                .unwrap()
                .visible_at_game_over
        );
    }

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
            advance: None,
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
    fn a_locomotive_that_disappears_in_motion_and_unearned_stock_are_detected() {
        use bevy::ecs::system::RunSystemOnce;
        let mut sim = Simulator::new(42);
        let o = sim.observe();
        let a = o.stations[0].id;
        let b = o.stations[1].id;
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
                        fraction: 0.5
                    }
                ]
            })
            .accepted
        );
        let world = sim.app.world_mut();
        world.init_resource::<ServiceAudit>();
        world.add_observer(before_return);
        let tr = world
            .query_filtered::<Entity, With<Train>>()
            .single(world)
            .unwrap();
        world.resource_mut::<Fleet>().locomotives = 0;
        world.run_system_once(check_fleet).unwrap();
        world.despawn(tr);
        let report = world.resource::<ServiceAudit>();
        assert_eq!(
            (report.fleet_limit_failures, report.fleet_grant_failures),
            (1, 1)
        );
        assert_eq!(
            (report.locomotive_returns, report.return_away_from_platform),
            (1, 1)
        );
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

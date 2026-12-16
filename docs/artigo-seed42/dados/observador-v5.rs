use audit_sim::{
    application::agent::Simulator,
    audit_world,
    game::{
        commands::{ActionPlan, ObjectId},
        maps::CityMap,
        modes::GameMode,
        network::Network,
        passengers::{PassengerEventKind, PassengerServiceEvent},
        simulation::{RailLeg, RetiringTrain, Train},
        transfers::PendingTransfer,
    },
};
use bevy::{ecs::message::MessageCursor, prelude::*};
use serde_json::json;
use std::{
    env,
    fs::File,
    io::{self, BufRead, BufWriter, Write},
};
fn main() {
    let args: Vec<_> = env::args().collect();
    let seed: u64 = args[1].parse().unwrap();
    let mut evs = BufWriter::new(File::create(&args[2]).unwrap());
    let mut sim = Simulator::with_map_mode(seed, CityMap::London, GameMode::Normal);
    let mut obs = sim.observe();
    let mut ok = serde_json::Value::Null;
    let stdin = io::stdin();
    let mut reader = stdin.lock().lines();
    let mut cursor = MessageCursor::<PassengerServiceEvent>::default();
    let mut n = 0;
    let mut rejected = 0;
    let mut boards = 0;
    let mut delivered = 0;
    let mut transferred = 0;
    let mut invalid = 0;
    let mut missing = 0;
    let mut disjoint = 0;
    let mut wrong_origin = 0;
    let mut withdrawing_board = 0;
    let mut oldgen_board = 0;
    let mut stale_link_board = 0;
    let mut oldgen_delivered = 0;
    let mut oldgen_transferred = 0;
    let mut red_active_and_disjoint = 0;
    let mut q = audit_world(&mut sim).query::<(&Train, &RailLeg)>();
    loop {
        println!("{}", json!([obs, ok]));
        io::stdout().flush().unwrap();
        if obs.terminal {
            break;
        }
        let plan: ActionPlan = serde_json::from_str(&reader.next().unwrap().unwrap()).unwrap();
        let outcome = sim.apply_plan(&plan);
        rejected += usize::from(!outcome.accepted);
        n += 1;
        ok = serde_json::to_value(outcome).unwrap();
        for _ in 0..20 {
            obs = sim.advance_ticks(1).observation;
            let w = audit_world(&mut sim);
            let net = w.resource::<Network>();
            let mut red_active = false;
            let mut red_disjoint = false;
            for (tr, l) in q.iter(w).filter(|(tr, _)| tr.line == 1) {
                let line = &net.lines[1];
                if tr.serves_leg(net, l)
                    && line
                        .connections()
                        .any(|(a, b)| (a == l.from && b == l.to) || (b == l.from && a == l.to))
                {
                    red_active = true;
                }
                if !line.stops.contains(&l.from) && !line.stops.contains(&l.to) {
                    red_disjoint = true;
                }
            }
            red_active_and_disjoint += usize::from(red_active && red_disjoint);
            for e in cursor.read(w.resource::<Messages<PassengerServiceEvent>>()) {
                let line = &net.lines[e.line];
                let leg = w.get::<RailLeg>(e.train);
                let edge = leg.is_some_and(|l| {
                    line.connections()
                        .any(|(a, b)| (a == l.from && b == l.to) || (a == l.to && b == l.from))
                });
                let train = w.get::<ObjectId>(e.train).map(|t| t.0);
                let tr = w.get::<Train>(e.train);
                let train_revision = tr.map(|v| v.track_revision);
                let native_serves = tr
                    .zip(leg)
                    .is_some_and(|(v, l)| v.line == e.line && v.serves_leg(net, l));
                let oldgen = train_revision.is_some_and(|g| g < net.generations[e.line]);
                let retiring = w.get::<RetiringTrain>(e.train).is_some()
                    || w.get::<PendingTransfer>(e.train).is_some();
                let at_origin = leg.is_some_and(|l| l.from == e.station);
                let removed = leg
                    .is_some_and(|l| !line.stops.contains(&l.from) && !line.stops.contains(&l.to));
                let kind = match e.kind {
                    PassengerEventKind::Boarded => {
                        boards += 1;
                        oldgen_board += usize::from(oldgen);
                        stale_link_board += usize::from(!native_serves);
                        invalid += usize::from(!edge);
                        missing += usize::from(leg.is_none());
                        disjoint += usize::from(removed);
                        wrong_origin += usize::from(!at_origin);
                        withdrawing_board += usize::from(retiring);
                        "boarded"
                    }
                    PassengerEventKind::Delivered => {
                        delivered += 1;
                        oldgen_delivered += usize::from(oldgen);
                        "delivered"
                    }
                    PassengerEventKind::Transferred => {
                        transferred += 1;
                        oldgen_transferred += usize::from(oldgen);
                        "transferred"
                    }
                };
                let oid = |e| w.get::<ObjectId>(e).map(|v| v.0);
                let endpoints = leg.map(|l| [oid(l.from), oid(l.to)]);
                let stops: Vec<_> = line.stops.iter().map(|e| oid(*e)).collect();
                writeln!(
                    evs,
                    "{}",
                    json!([
                        obs.tick,
                        e.at,
                        kind,
                        e.line,
                        train,
                        oid(e.station),
                        endpoints,
                        stops,
                        line.closed,
                        edge,
                        at_origin,
                        retiring,
                        train_revision,
                        net.generations[e.line],
                        native_serves
                    ])
                )
                .unwrap();
            }
            if obs.terminal || !obs.upgrade_offers.is_empty() {
                break;
            }
        }
    }
    assert_eq!(obs.score, delivered);
    eprintln!(
        "{}",
        json!({"seed":seed,"rules_version":obs.rules_version,"tick":obs.tick,"score":obs.score,"terminal":obs.terminal,"decisions":n,"rejected":rejected,"boarded":boards,"delivered":delivered,"transferred":transferred,"boarded_on_inactive_edge":invalid,"boarded_fully_disjoint":disjoint,"boarded_without_leg":missing,"boarded_at_wrong_origin":wrong_origin,"boarded_withdrawing":withdrawing_board,"boarded_on_unserved_physical_link":stale_link_board,"boarded_old_generation":oldgen_board,"delivered_old_generation_live_train":oldgen_delivered,"transferred_old_generation_live_train":oldgen_transferred,"ticks_red_active_and_fully_disjoint":red_active_and_disjoint})
    );
}

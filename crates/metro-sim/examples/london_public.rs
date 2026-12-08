//! Public command runner for cross-version benchmarks and external policies.
use metro_sim::application::agent::Simulator;
use metro_sim::game::commands::ActionPlan;
use std::io::{self, BufRead, Write};
fn main() {
    let mut args = std::env::args().skip(1);
    let seed: u64 = args.next().expect("seed").parse().expect("numeric seed");
    let interval: u64 = args
        .next()
        .expect("interval")
        .parse()
        .expect("numeric interval");
    assert!(interval > 0);
    let mut s = Simulator::new(seed);
    let mut o = s.observe();
    let mut ack = None;
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut input = io::stdin().lock().lines();
    loop {
        serde_json::to_writer(&mut out, &(&o, &ack)).unwrap();
        writeln!(out).unwrap();
        out.flush().unwrap();
        if o.terminal {
            break;
        }
        let p: ActionPlan =
            serde_json::from_str(&input.next().expect("action").unwrap()).expect("public action");
        ack = Some(s.apply_plan(&p));
        o = s.advance_ticks(interval).observation;
    }
}

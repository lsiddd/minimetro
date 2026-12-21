//! One public game transcript on stdin per line, one terminal audit on stdout.
use metro_sim::application::agent::audit::{LondonReplay, audit_london_ending};
use std::io::{self, BufRead};
fn main() {
    let include_ending = match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => false,
        [flag] if flag == "--ending" => true,
        _ => {
            eprintln!("usage: london_audit [--ending]");
            std::process::exit(1);
        }
    };
    for s in io::stdin().lock().lines().map_while(Result::ok) {
        let input = serde_json::from_str::<LondonReplay>(&s).map_err(|e| e.to_string());
        match input.and_then(audit_london_ending) {
            Ok((a, station)) => {
                if include_ending {
                    println!(
                        "{}",
                        serde_json::json!({"audit": a, "overcrowded_station": station})
                    );
                } else {
                    println!("{}", serde_json::to_string(&a).unwrap());
                }
                if !a.valid() {
                    std::process::exit(2)
                }
            }
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1)
            }
        }
    }
}

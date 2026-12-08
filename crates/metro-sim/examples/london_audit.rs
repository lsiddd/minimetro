//! One public game transcript on stdin per line, one terminal audit on stdout.
use metro_sim::application::agent::audit::{LondonReplay, audit_london_episode};
use std::io::{self, BufRead};
fn main() {
    for s in io::stdin().lock().lines().map_while(Result::ok) {
        let input = serde_json::from_str::<LondonReplay>(&s).map_err(|e| e.to_string());
        match input.and_then(audit_london_episode) {
            Ok(a) => {
                println!("{}", serde_json::to_string(&a).unwrap());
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

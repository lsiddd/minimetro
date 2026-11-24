//! Deterministic accelerated sessions with continuous invariant checks and replay diagnostics.
#[path = "../tests/support/campaign.rs"]
mod campaign;

pub fn scenario_main() {
    let mut seed = 42;
    let mut steps = 20_000;
    let mut artifacts = None;
    let mut args = crate::case_args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--seed" => {
                seed = args
                    .next()
                    .expect("--seed requires a value")
                    .parse()
                    .expect("u64 seed")
            }
            "--steps" => {
                steps = args
                    .next()
                    .expect("--steps requires a value")
                    .parse()
                    .expect("Positive step count")
            }
            "--artifacts" => {
                artifacts = Some(std::path::PathBuf::from(
                    args.next().expect("--artifacts requires a path"),
                ))
            }
            "--help" => {
                println!("simulation_campaign [--seed U64] [--steps N] [--artifacts DIR]");
                return;
            }
            _ => panic!("Unknown argument: {arg}"),
        }
    }
    let temporary = artifacts.is_none();
    let artifacts = artifacts.unwrap_or_else(|| {
        std::env::temp_dir().join(format!(
            "minimetro-campaign-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    });
    println!(
        "Campaign seed={seed}, steps={steps}, artifacts={}",
        artifacts.display()
    );
    let report = campaign::run(campaign::Config {
        seed,
        steps,
        artifacts: artifacts.clone(),
    });
    if temporary {
        std::fs::remove_dir_all(artifacts).expect("Remove temporary campaign files");
    }
    println!(
        "{} updates, {:.1}s simulated, {} deliveries, {} upgrades, {} restarts, {} checkpoints in {:.2}s",
        report.updates,
        report.simulated_seconds,
        report.delivered,
        report.upgrades,
        report.restarts,
        report.checkpoints,
        report.wall_seconds
    );
}

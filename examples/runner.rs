//! One executable for bounded deterministic and graphical regression cases.
#[path = "support/artifacts.rs"]
mod artifacts;
#[macro_use]
#[path = "support/scenario.rs"]
mod scenario;
#[path = "support/map_catalogue.rs"]
mod map_catalogue;

mod agent_smoke;
mod allocation_smoke;
mod audio_playback;
mod bypass_smoke;
mod convoy_journey_smoke;
mod demand_stress;
mod direction_smoke;
mod edit_smoke;
mod engine_perf;
mod focus_smoke;
mod growth_smoke;
mod guide_smoke;
mod insert_smoke;
mod interchange_smoke;
mod island_smoke;
mod journey_smoke;
mod maps_smoke;
mod night_smoke;
mod palette_smoke;
mod parallel_smoke;
mod partial_smoke;
mod photo_smoke;
mod preferences_smoke;
mod pressure_smoke;
mod resume_smoke;
mod reverse_smoke;
mod river_smoke;
mod routing_perf;
mod simulation_campaign;
mod smoke;
mod statistics_smoke;
mod terminal_smoke;
mod timelapse_smoke;
mod traffic_smoke;
mod train_smoke;
mod vehicle_drag_smoke;
mod view_smoke;
mod weekly_smoke;

macro_rules! scenarios {
    ($($name:ident),+ $(,)?) => {
        const SCENARIOS: &[(&str, fn())] = &[$((stringify!($name), $name::scenario_main)),+];
    };
}

scenarios!(
    agent_smoke,
    allocation_smoke,
    audio_playback,
    bypass_smoke,
    convoy_journey_smoke,
    demand_stress,
    direction_smoke,
    edit_smoke,
    engine_perf,
    focus_smoke,
    growth_smoke,
    guide_smoke,
    insert_smoke,
    interchange_smoke,
    island_smoke,
    journey_smoke,
    maps_smoke,
    night_smoke,
    palette_smoke,
    parallel_smoke,
    partial_smoke,
    photo_smoke,
    preferences_smoke,
    pressure_smoke,
    resume_smoke,
    reverse_smoke,
    river_smoke,
    routing_perf,
    simulation_campaign,
    smoke,
    statistics_smoke,
    terminal_smoke,
    timelapse_smoke,
    traffic_smoke,
    train_smoke,
    vehicle_drag_smoke,
    view_smoke,
    weekly_smoke,
);

fn case_args() -> impl Iterator<Item = String> {
    std::env::args().take(1).chain(std::env::args().skip(2))
}
fn main() {
    let case = std::env::args().nth(1).unwrap_or_else(|| "--list".into());
    if case != "--list"
        && !matches!(
            case.as_str(),
            "audio_playback"
                | "simulation_campaign"
                | "engine_perf"
                | "routing_perf"
                | "demand_stress"
        )
    {
        let seed = std::env::var("MINIMETRO_SEED")
            .expect("Graphical scenarios require an explicit MINIMETRO_SEED for reproduction");
        seed.parse::<u64>().expect("MINIMETRO_SEED must be a u64");
    }
    if case == "--list" {
        for (name, _) in SCENARIOS {
            println!("{name}");
        }
    } else if let Some((_, run)) = SCENARIOS.iter().find(|(name, _)| *name == case) {
        run();
    } else {
        eprintln!("Unknown scenario: {case}; use --list");
        std::process::exit(2);
    }
}

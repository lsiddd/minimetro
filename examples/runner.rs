//! One executable for bounded deterministic and graphical regression cases.
#[path = "support/artifacts.rs"]
mod artifacts;
#[macro_use]
#[path = "support/scenario.rs"]
mod scenario;
#[path = "support/map_catalogue.rs"]
mod map_catalogue;

macro_rules! scenarios {
    ($($name:ident),+ $(,)?) => {
        $(mod $name;)+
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
    if case == "--list" {
        for (name, _) in SCENARIOS {
            println!("{name}");
        }
        return;
    }
    let Some((_, run)) = SCENARIOS.iter().find(|(name, _)| *name == case) else {
        eprintln!("Unknown scenario: {case}; use --list");
        std::process::exit(2);
    };
    if !matches!(
        case.as_str(),
        "audio_playback" | "simulation_campaign" | "engine_perf" | "routing_perf" | "demand_stress"
    ) && std::env::var("MINIMETRO_SEED")
        .ok()
        .and_then(|seed| seed.parse::<u64>().ok())
        .is_none()
    {
        eprintln!("Graphical scenarios require MINIMETRO_SEED to be a u64");
        std::process::exit(2);
    }
    run();
}

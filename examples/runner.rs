//! One executable for bounded deterministic and graphical regression cases.
#[path = "support/artifacts.rs"]
mod artifacts;
#[macro_use]
#[path = "support/scenario.rs"]
mod scenario;
mod agent_smoke;
mod allocation_smoke;
mod audio_smoke;
mod bypass_smoke;
mod convoy_journey_smoke;
mod creative_smoke;
mod demand_stress;
mod direction_smoke;
mod edit_smoke;
mod endless_smoke;
mod engine_perf;
mod extreme_smoke;
mod focus_smoke;
mod growth_smoke;
mod guide_smoke;
mod insert_smoke;
mod interchange_smoke;
mod island_smoke;
mod journey_smoke;
mod lifecycle_smoke;
#[path = "support/map_catalogue.rs"]
mod map_catalogue;
mod maps_smoke;
mod night_smoke;
mod palette_smoke;
mod parallel_smoke;
mod partial_smoke;
mod passenger_smoke;
mod photo_smoke;
mod preferences_smoke;
mod pressure_smoke;
mod queue_smoke;
mod render_campaign;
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
mod visual_fidelity;
mod weekly_smoke;

fn case_args() -> impl Iterator<Item = String> {
    std::env::args().take(1).chain(std::env::args().skip(2))
}
fn main() {
    let case = std::env::args().nth(1).unwrap_or_else(|| "--list".into());
    if case != "--list"
        && !matches!(
            case.as_str(),
            "simulation_campaign" | "engine_perf" | "routing_perf" | "demand_stress"
        )
    {
        let seed = std::env::var("MINIMETRO_SEED")
            .expect("Graphical scenarios require an explicit MINIMETRO_SEED for reproduction");
        seed.parse::<u64>().expect("MINIMETRO_SEED must be a u64");
    }
    match case.as_str() {
        "agent_smoke" => agent_smoke::scenario_main(),
        "allocation_smoke" => allocation_smoke::scenario_main(),
        "audio_smoke" => audio_smoke::scenario_main(),
        "bypass_smoke" => bypass_smoke::scenario_main(),
        "convoy_journey_smoke" => convoy_journey_smoke::scenario_main(),
        "creative_smoke" => creative_smoke::scenario_main(),
        "demand_stress" => demand_stress::scenario_main(),
        "direction_smoke" => direction_smoke::scenario_main(),
        "edit_smoke" => edit_smoke::scenario_main(),
        "endless_smoke" => endless_smoke::scenario_main(),
        "engine_perf" => engine_perf::scenario_main(),
        "extreme_smoke" => extreme_smoke::scenario_main(),
        "focus_smoke" => focus_smoke::scenario_main(),
        "growth_smoke" => growth_smoke::scenario_main(),
        "guide_smoke" => guide_smoke::scenario_main(),
        "insert_smoke" => insert_smoke::scenario_main(),
        "interchange_smoke" => interchange_smoke::scenario_main(),
        "island_smoke" => island_smoke::scenario_main(),
        "journey_smoke" => journey_smoke::scenario_main(),
        "lifecycle_smoke" => lifecycle_smoke::scenario_main(),
        "maps_smoke" => maps_smoke::scenario_main(),
        "night_smoke" => night_smoke::scenario_main(),
        "palette_smoke" => palette_smoke::scenario_main(),
        "parallel_smoke" => parallel_smoke::scenario_main(),
        "partial_smoke" => partial_smoke::scenario_main(),
        "passenger_smoke" => passenger_smoke::scenario_main(),
        "photo_smoke" => photo_smoke::scenario_main(),
        "preferences_smoke" => preferences_smoke::scenario_main(),
        "pressure_smoke" => pressure_smoke::scenario_main(),
        "queue_smoke" => queue_smoke::scenario_main(),
        "render_campaign" => render_campaign::scenario_main(),
        "resume_smoke" => resume_smoke::scenario_main(),
        "reverse_smoke" => reverse_smoke::scenario_main(),
        "river_smoke" => river_smoke::scenario_main(),
        "routing_perf" => routing_perf::scenario_main(),
        "simulation_campaign" => simulation_campaign::scenario_main(),
        "smoke" => smoke::scenario_main(),
        "statistics_smoke" => statistics_smoke::scenario_main(),
        "terminal_smoke" => terminal_smoke::scenario_main(),
        "timelapse_smoke" => timelapse_smoke::scenario_main(),
        "traffic_smoke" => traffic_smoke::scenario_main(),
        "train_smoke" => train_smoke::scenario_main(),
        "vehicle_drag_smoke" => vehicle_drag_smoke::scenario_main(),
        "view_smoke" => view_smoke::scenario_main(),
        "visual_fidelity" => visual_fidelity::scenario_main(),
        "weekly_smoke" => weekly_smoke::scenario_main(),
        "--list" => println!(
            "agent_smoke\nallocation_smoke\naudio_smoke\nbypass_smoke\nconvoy_journey_smoke\ncreative_smoke\ndemand_stress\ndirection_smoke\nedit_smoke\nendless_smoke\nengine_perf\nextreme_smoke\nfocus_smoke\ngrowth_smoke\nguide_smoke\ninsert_smoke\ninterchange_smoke\nisland_smoke\njourney_smoke\nlifecycle_smoke\nmaps_smoke\nnight_smoke\npalette_smoke\nparallel_smoke\npartial_smoke\npassenger_smoke\nphoto_smoke\npreferences_smoke\npressure_smoke\nqueue_smoke\nrender_campaign\nresume_smoke\nreverse_smoke\nriver_smoke\nrouting_perf\nsimulation_campaign\nsmoke\nstatistics_smoke\nterminal_smoke\ntimelapse_smoke\ntraffic_smoke\ntrain_smoke\nvehicle_drag_smoke\nview_smoke\nvisual_fidelity\nweekly_smoke"
        ),
        _ => {
            eprintln!("Unknown scenario: {case}; use --list");
            std::process::exit(2);
        }
    }
}

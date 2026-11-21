//! Controlled growth/demand probe. No routes and no overload loss: this isolates
//! city agendas from a player's transport policy. It is not an original-game RNG match.
use bevy::{prelude::*, time::TimeUpdateStrategy};
use metro_sim::{
    application::session::SessionAction,
    game::{
        maps::{CityMap, MapSelection},
        modes::{GameMode, ModeSelection},
        passengers::{PassengerStats, StationQueue},
        state::{DAY_SECONDS, GameClock},
        stations::{STATION_RADIUS, Shape, Station},
        terrain::Terrain,
    },
};
use std::time::Duration;

#[test]
fn london_four_week_calendars_preserve_population_and_native_first_growth_agenda() {
    let mut samples = Vec::new();
    for seed in [42, 91, 713, 910001] {
        let mut app = metro_sim::build_seeded_headless_app(seed);
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO));
        app.world_mut().resource_mut::<MapSelection>().selected = CityMap::London;
        app.world_mut().resource_mut::<ModeSelection>().selected = GameMode::Endless;
        app.update();
        app.world_mut().write_message(SessionAction::NewGame);
        app.update();
        app.update();
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1. / 60.,
        )));
        for week in 1..=4 {
            for _ in 0..(7. * DAY_SECONDS * 60.) as usize {
                app.update();
            }
            let world = app.world_mut();
            let elapsed = world.resource::<GameClock>().elapsed;
            assert!((elapsed - f64::from(week) * 7. * DAY_SECONDS).abs() < 0.02);
            let stats = world.resource::<PassengerStats>().clone();
            let terrain = world.resource::<Terrain>().clone();
            let mut shapes = [0; 10];
            let mut waiting = [0; 10];
            let mut stations = world.query::<(&Station, &StationQueue)>();
            let mut count = 0;
            for (station, queue) in stations.iter(world) {
                count += 1;
                shapes[Shape::ALL.iter().position(|s| *s == station.shape).unwrap()] += 1;
                assert!(terrain.is_land(station.position, STATION_RADIUS + 8.));
                for passenger in &queue.passengers {
                    waiting[Shape::ALL
                        .iter()
                        .position(|s| *s == passenger.destination)
                        .unwrap()] += 1;
                }
            }
            assert_eq!(stats.delivered, 0);
            assert_eq!(stats.generated, waiting.iter().sum::<u64>());
            if week == 1 {
                assert_eq!(
                    count, 8,
                    "three initial plus the five native first-agenda spawns, seed {seed}"
                );
            }
            samples.push(serde_json::json!({"seed":seed,"day":week*7,"elapsed":elapsed,"stations":count,"shapes":shapes,"generated":stats.generated,"waiting_by_destination":waiting}));
        }
    }
    if let Ok(path) = std::env::var("MINIMETRO_LONDON_METRICS") {
        std::fs::write(path, serde_json::to_string_pretty(&serde_json::json!({"rules_version":metro_sim::game::RULES_VERSION,"scope":"London; four seeded runs, four weeks; Endless without routes isolates growth/demand and suppresses defeat; no native RNG equivalence claimed","shape_order":Shape::ALL,"samples":samples})).unwrap()).unwrap();
    }
}

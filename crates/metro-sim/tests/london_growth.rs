use bevy::time::TimeUpdateStrategy;
use metro_sim::{
    application::session::SessionAction,
    game::{
        maps::{CityMap, MapSelection},
        modes::{GameMode, ModeSelection},
        passengers::{PassengerStats, StationQueue},
        state::{DAY_SECONDS, GameClock},
        stations::{STATION_RADIUS, Station},
        terrain::Terrain,
    },
};
use std::time::Duration;

#[test]
fn london_conserves_passengers_for_four_weeks_and_spawns_five_stations_in_week_one() {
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
            let mut waiting = 0;
            let mut stations = world.query::<(&Station, &StationQueue)>();
            let mut count = 0;
            for (station, queue) in stations.iter(world) {
                count += 1;
                assert!(terrain.is_land(station.position, STATION_RADIUS + 8.));
                waiting += queue.passengers.len() as u64;
            }
            assert_eq!(stats.delivered, 0);
            assert_eq!(stats.generated, waiting);
            if week == 1 {
                assert_eq!(
                    count, 8,
                    "three initial stations plus the five scheduled spawns, seed {seed}"
                );
            }
        }
    }
}

//! Procedural station placement, independent of presentation and pointer input.
use crate::game::{
    growth::{GrowthScheduler, SpawnKind},
    passengers::StationQueue,
    random::Random,
    state::Overcrowding,
    terrain::Terrain,
};
use bevy::prelude::*;

pub const STATION_RADIUS: f32 = 10.150;
pub const MIN_SPACING: f32 = 100.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Shape {
    Circle,
    Triangle,
    Square,
    Diamond,
    Pentagon,
    Star,
    Cross,
    Wedge,
    Egg,
    Gem,
}

impl Shape {
    pub const BASIC: [Self; 3] = [Self::Circle, Self::Triangle, Self::Square];
    pub const SPECIAL: [Self; 7] = [
        Self::Diamond,
        Self::Pentagon,
        Self::Star,
        Self::Cross,
        Self::Wedge,
        Self::Egg,
        Self::Gem,
    ];
    pub const ALL: [Self; 10] = [
        Self::Circle,
        Self::Triangle,
        Self::Square,
        Self::Diamond,
        Self::Pentagon,
        Self::Star,
        Self::Cross,
        Self::Wedge,
        Self::Egg,
        Self::Gem,
    ];
    pub fn is_special(self) -> bool {
        Self::SPECIAL.contains(&self)
    }
}

#[derive(Component, Debug, Clone, serde::Serialize, serde::Deserialize)]
#[require(StationQueue, Overcrowding)]
pub struct Station {
    pub shape: Shape,
    #[serde(with = "crate::game::serialization::vec2")]
    pub position: Vec2,
}

/// A seeded generator makes placement reproducible in tests and saved games.
#[derive(Resource, Default, Clone, serde::Serialize, serde::Deserialize)]
pub struct CityGenerator {
    random: Random,
    pub(crate) growth: GrowthScheduler,
    square_spawns: u32,
}

impl CityGenerator {
    pub(super) fn reseed_training(
        &mut self,
        placement_seed: u64,
        growth_seed: u64,
        profile: crate::game::maps::GrowthProfile,
    ) {
        let elapsed = self.growth.elapsed();
        self.random = Random::seeded(placement_seed);
        // Rebuild only the schedule. Earlier stations, replacements and square counts
        // belong to the root, while the old queue contains pre-drawn future events.
        self.growth = GrowthScheduler::seeded(growth_seed);
        self.growth.tick_for_city(elapsed, profile);
    }

    pub(crate) fn save_valid(&self) -> bool {
        self.growth.save_valid()
    }
    /// Independent prior for a reconstructed public scenario, not a posterior.
    pub fn public_scenario_prior(
        placement_seed: u64,
        growth_seed: u64,
        elapsed: f64,
        city: crate::game::maps::CityMap,
        squares: u32,
    ) -> Self {
        let mut generator = Self::seeded(growth_seed);
        generator.random = Random::seeded(placement_seed);
        generator
            .growth
            .tick_for_city(elapsed.max(0.), city.rules().growth);
        generator.square_spawns = squares;
        generator
    }
    pub fn seeded(seed: u64) -> Self {
        Self {
            random: Random::seeded(seed),
            growth: GrowthScheduler::seeded(seed),
            square_spawns: 0,
        }
    }

    fn resolve_shape(&mut self, kind: SpawnKind, existing: &[Shape]) -> Option<Shape> {
        match kind {
            SpawnKind::Circle => Some(Shape::Circle),
            SpawnKind::Triangle => Some(Shape::Triangle),
            SpawnKind::Square => Some(Shape::Square),
            SpawnKind::Special => {
                let available = Shape::SPECIAL
                    .into_iter()
                    .filter(|shape| !existing.contains(shape))
                    .collect::<Vec<_>>();
                (!available.is_empty()).then(|| available[self.random.index(available.len())])
            }
        }
    }
    fn replacement_target(
        &mut self,
        shape: Shape,
        stations: impl Iterator<Item = (Entity, Shape)>,
    ) -> Option<Entity> {
        // Official Workshop guide: these three shapes replace any non-special
        // station on half their appearances, including a sole basic shape.
        if !matches!(shape, Shape::Star | Shape::Cross | Shape::Wedge) || self.random.unit() >= 0.5
        {
            return None;
        }
        let mut candidates = stations
            .filter(|(_, existing)| !existing.is_special())
            .map(|(entity, _)| entity)
            .collect::<Vec<_>>();
        // Archetype iteration may change when a station receives an upgrade.
        candidates.sort_by_key(|entity| entity.to_bits());
        (!candidates.is_empty()).then(|| candidates[self.random.index(candidates.len())])
    }
    pub fn next_station(
        &mut self,
        occupied: &[Vec2],
        shape: Shape,
        terrain: &Terrain,
    ) -> Option<Station> {
        self.next_station_in(occupied, shape, terrain, Vec2::new(380., 220.))
    }
    pub fn next_station_in(
        &mut self,
        occupied: &[Vec2],
        shape: Shape,
        terrain: &Terrain,
        half_size: Vec2,
    ) -> Option<Station> {
        crate::game::placement::find_position(&mut self.random, occupied, terrain, half_size)
            .map(|position| Station { shape, position })
    }
    pub fn next_station_for_city(
        &mut self,
        occupied: &[Vec2],
        shape: Shape,
        terrain: &Terrain,
        half_size: Vec2,
        city: crate::game::maps::CityMap,
    ) -> Option<Station> {
        let rules = city.rules();
        if shape == Shape::Square
            && rules
                .maximum_squares
                .is_some_and(|limit| self.square_spawns >= limit)
        {
            return None;
        }
        let position = if city == crate::game::maps::CityMap::London {
            let typed = occupied
                .iter()
                .map(|point| (*point, Shape::Circle))
                .collect::<Vec<_>>();
            crate::game::placement::find_london_position(
                &mut self.random,
                &typed,
                terrain,
                half_size,
                shape,
                self.growth.elapsed(),
            )
        } else {
            crate::game::placement::find_position_where(
                &mut self.random,
                occupied,
                terrain,
                half_size,
                rules.station_spacing,
                |point| city.allows_station(shape, point, terrain),
            )
        }?;
        if shape == Shape::Square {
            self.square_spawns = self.square_spawns.saturating_add(1);
        }
        Some(Station { shape, position })
    }
    fn next_station_for_london(
        &mut self,
        occupied: &[(Vec2, Shape)],
        shape: Shape,
        terrain: &Terrain,
        half_size: Vec2,
    ) -> Option<Station> {
        crate::game::placement::find_london_position(
            &mut self.random,
            occupied,
            terrain,
            half_size,
            shape,
            self.growth.elapsed(),
        )
        .map(|position| Station { shape, position })
    }
    fn london_special(&mut self, existing: &[Shape]) -> Option<Shape> {
        crate::game::maps::london::SPECIAL_ORDER
            .into_iter()
            .find(|shape| !existing.contains(shape))
    }
}

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StationGrowthSet;

pub struct StationsPlugin;
impl Plugin for StationsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Terrain>()
            .init_resource::<CityGenerator>()
            .add_systems(Startup, initial_stations)
            .add_systems(
                FixedUpdate,
                grow_city
                    .in_set(StationGrowthSet)
                    .before(crate::game::simulation::SimulationSet::Create)
                    .before(crate::game::state::LifecycleSet)
                    .run_if(crate::game::state::simulation_running),
            );
    }
}

pub fn initial_stations(
    mut commands: Commands,
    mut generator: ResMut<CityGenerator>,
    terrain: Res<Terrain>,
    maps: Option<Res<crate::game::maps::MapSelection>>,
) {
    let city = maps
        .as_ref()
        .map_or(crate::game::maps::CityMap::Procedural, |maps| maps.active);
    let rules = city.rules();
    let mut occupied = Vec::new();
    for &shape in rules.initial_stations {
        if let Some(station) = generator.next_station_for_city(
            &occupied,
            shape,
            &terrain,
            crate::game::expansion::growth_half_size(0., city),
            city,
        ) {
            occupied.push(station.position);
            commands.spawn((station, rules.queue()));
        }
    }
}

type GrowthContext<'w> = (
    Option<Res<'w, crate::game::modes::ModeSelection>>,
    Option<Res<'w, crate::game::state::GameClock>>,
    Option<Res<'w, crate::game::maps::MapSelection>>,
);
fn grow_city(
    mut commands: Commands,
    time: Res<Time<Fixed>>,
    mut generator: ResMut<CityGenerator>,
    stations: Query<(Entity, &Station)>,
    terrain: Res<Terrain>,
    context: GrowthContext,
) {
    let (mode, clock, maps) = context;
    if mode.is_some_and(|mode| mode.active == crate::game::modes::GameMode::Creative) {
        return;
    }
    let city = maps
        .as_ref()
        .map_or(crate::game::maps::CityMap::Procedural, |maps| maps.active);
    let rules = city.rules();
    let due = generator
        .growth
        .tick_for_city(time.delta_secs_f64(), rules.growth);
    if due.is_empty() {
        return;
    }
    let mut nodes = stations
        .iter()
        .map(|(entity, station)| (entity, station.shape, station.position))
        .collect::<Vec<_>>();
    let mut occupied = nodes
        .iter()
        .map(|(_, _, position)| *position)
        .collect::<Vec<_>>();
    for kind in due {
        let existing = nodes.iter().map(|(_, shape, _)| *shape).collect::<Vec<_>>();
        let resolved = if city == crate::game::maps::CityMap::London && kind == SpawnKind::Special {
            generator.london_special(&existing)
        } else {
            generator.resolve_shape(kind, &existing)
        };
        let Some(shape) = resolved else {
            continue;
        };
        if let Some(target) = generator.replacement_target(
            shape,
            nodes.iter().map(|(entity, shape, _)| (*entity, *shape)),
        ) {
            let (_, previous, position) = nodes
                .iter_mut()
                .find(|(entity, _, _)| *entity == target)
                .unwrap();
            *previous = shape;
            commands.entity(target).insert(Station {
                shape,
                position: *position,
            });
        } else if let Some(station) = {
            let bounds = crate::game::expansion::growth_half_size(
                clock.as_ref().map_or(0., |clock| clock.elapsed),
                city,
            );
            if city == crate::game::maps::CityMap::London {
                let typed = nodes
                    .iter()
                    .map(|(_, shape, point)| (*point, *shape))
                    .collect::<Vec<_>>();
                generator.next_station_for_london(&typed, shape, &terrain, bounds)
            } else {
                generator.next_station_for_city(&occupied, shape, &terrain, bounds, city)
            }
        } {
            occupied.push(station.position);
            let position = station.position;
            let entity = commands.spawn((station, rules.queue())).id();
            nodes.push((entity, shape, position));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn training_fork_rebuilds_the_pending_station_calendar_at_the_original_time() {
        let profile = crate::game::maps::GrowthProfile::London;
        let elapsed = 46.33 * crate::game::state::DAY_SECONDS;
        let mut first = CityGenerator::seeded(42);
        first.growth.tick_for_city(elapsed, profile);
        first.square_spawns = 4;
        let mut second = CityGenerator::seeded(812);
        second.growth.tick_for_city(elapsed, profile);
        first.reseed_training(991, 913, profile);
        second.reseed_training(991, 913, profile);
        assert_eq!(first.square_spawns, 4);
        assert_eq!(first.growth.elapsed(), elapsed);
        assert_eq!(
            serde_json::to_value(&first.growth).unwrap(),
            serde_json::to_value(&second.growth).unwrap()
        );
    }

    #[test]
    fn seeded_generation_is_reproducible_and_keeps_stations_apart() {
        let mut a = CityGenerator::seeded(42);
        let mut b = CityGenerator::seeded(42);
        let mut occupied = Vec::new();
        for _ in 0..24 {
            let first = a.next_station(&occupied, Shape::Circle, &Terrain::river_map());
            let second = b.next_station(&occupied, Shape::Circle, &Terrain::river_map());
            assert_eq!(
                first.as_ref().map(|s| s.position),
                second.as_ref().map(|s| s.position)
            );
            if let Some(s) = first {
                assert!(
                    occupied
                        .iter()
                        .all(|p| p.distance(s.position) >= MIN_SPACING)
                );
                assert!(Terrain::river_map().is_land(s.position, STATION_RADIUS + 8.0));
                assert!(s.position.x.abs() <= 380.0 && s.position.y.abs() <= 220.0);
                occupied.push(s.position);
            }
        }
        assert!(occupied.len() >= 20);
    }
    #[test]
    fn fixed_growth_is_identical_across_render_rates_and_respects_a_mid_pattern_pause() {
        use bevy::{state::app::StatesPlugin, time::TimeUpdateStrategy};
        fn app(milliseconds: u64) -> App {
            let mut app = App::new();
            app.add_plugins((
                crate::test_support::minimal_plugins(),
                StatesPlugin,
                crate::game::state::GameStatePlugin,
                StationsPlugin,
            ))
            .insert_state(crate::game::state::GameState::Playing)
            .insert_resource(CityGenerator::seeded(42))
            .insert_resource(TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_millis(milliseconds),
            ));
            app.update();
            app
        }
        fn snapshot(app: &mut App) -> Vec<(Shape, Vec2)> {
            let world = app.world_mut();
            let mut stations = world
                .query::<(Entity, &Station)>()
                .iter(world)
                .map(|(entity, station)| (entity, station.shape, station.position))
                .collect::<Vec<_>>();
            stations.sort_by_key(|(entity, _, _)| entity.to_bits());
            stations
                .into_iter()
                .map(|(_, shape, point)| (shape, point))
                .collect()
        }
        let mut fast = app(25);
        let mut slow = app(125);
        for _ in 0..6000 {
            fast.update();
        }
        for _ in 0..400 {
            slow.update();
        }
        slow.world_mut()
            .resource_mut::<NextState<crate::game::state::GameState>>()
            .set(crate::game::state::GameState::Paused);
        let before = snapshot(&mut slow);
        for _ in 0..200 {
            slow.update();
        }
        assert_eq!(snapshot(&mut slow), before);
        slow.world_mut()
            .resource_mut::<NextState<crate::game::state::GameState>>()
            .set(crate::game::state::GameState::Playing);
        for _ in 0..800 {
            slow.update();
        }
        assert!(snapshot(&mut fast).len() > 6);
        assert_eq!(snapshot(&mut fast), snapshot(&mut slow));
        assert_eq!(
            fast.world()
                .resource::<crate::game::state::GameClock>()
                .elapsed,
            slow.world()
                .resource::<crate::game::state::GameClock>()
                .elapsed
        );
    }
    #[test]
    fn catch_up_growth_reserves_space_for_every_station_created_in_the_same_tick() {
        use bevy::{state::app::StatesPlugin, time::TimeUpdateStrategy};
        let mut app = App::new();
        app.add_plugins((
            crate::test_support::minimal_plugins(),
            StatesPlugin,
            crate::game::state::GameStatePlugin,
            StationsPlugin,
        ))
        .insert_state(crate::game::state::GameState::Playing)
        .insert_resource(CityGenerator::seeded(42))
        .insert_resource(Time::<Fixed>::from_seconds(100.))
        .insert_resource(TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_secs(100),
        ));
        app.world_mut()
            .resource_mut::<Time<Virtual>>()
            .set_max_delta(std::time::Duration::from_secs(100));
        app.update();
        app.update();
        let world = app.world_mut();
        let positions = world
            .query::<&Station>()
            .iter(world)
            .map(|station| station.position)
            .collect::<Vec<_>>();
        assert!(
            positions.len() >= 7,
            "The overdue sequence lost growth events"
        );
        for (index, point) in positions.iter().enumerate() {
            assert!(
                positions
                    .iter()
                    .skip(index + 1)
                    .all(|other| point.distance(*other) >= MIN_SPACING)
            );
        }
    }
    #[test]
    fn late_live_growth_uses_the_expanded_area_without_moving_existing_stations() {
        use bevy::{state::app::StatesPlugin, time::TimeUpdateStrategy};
        let mut app = App::new();
        app.add_plugins((
            crate::test_support::minimal_plugins(),
            StatesPlugin,
            crate::game::state::GameStatePlugin,
            StationsPlugin,
        ))
        .insert_state(crate::game::state::GameState::Playing)
        .insert_resource(CityGenerator::seeded(42))
        .insert_resource(TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_millis(250),
        ));
        app.update();
        let original = app
            .world_mut()
            .query::<(Entity, &Station)>()
            .iter(app.world())
            .map(|(entity, station)| (entity, station.position))
            .collect::<Vec<_>>();
        assert_eq!(original.len(), 3);
        for (_, point) in &original {
            assert!(point.x.abs() <= 380. && point.y.abs() <= 220.);
        }
        app.world_mut()
            .resource_mut::<crate::game::state::GameClock>()
            .elapsed = 56. * crate::game::state::DAY_SECONDS;
        for _ in 0..650 {
            app.update();
        }
        let world = app.world_mut();
        for (entity, point) in original {
            assert_eq!(world.get::<Station>(entity).unwrap().position, point);
        }
        let terrain = world.resource::<Terrain>().clone();
        let mut stations = world.query::<&Station>();
        assert!(
            stations
                .iter(world)
                .any(|station| station.position.x.abs() > 380. || station.position.y.abs() > 220.)
        );
        for station in stations.iter(world) {
            assert!(station.position.x.abs() <= 684. && station.position.y.abs() <= 396.);
            assert!(terrain.is_land(station.position, STATION_RADIUS + 8.));
        }
    }
    #[test]
    fn live_city_grows_beyond_twenty_four_stations_and_pause_still_freezes_growth() {
        use crate::game::modes::GameMode;
        use crate::game::modes::ModeSelection;
        use crate::game::state::GameClock;
        use crate::game::state::GameState;
        use bevy::{state::app::StatesPlugin, time::TimeUpdateStrategy};
        let mut app = App::new();
        app.add_plugins((
            crate::test_support::minimal_plugins(),
            StatesPlugin,
            crate::game::state::GameStatePlugin,
            StationsPlugin,
        ))
        .insert_state(GameState::Playing)
        .insert_resource(CityGenerator::seeded(42))
        .insert_resource(ModeSelection {
            selected: GameMode::Endless,
            active: GameMode::Endless,
        })
        .insert_resource(TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_millis(250),
        ));
        app.update();
        let original = app
            .world_mut()
            .query::<(Entity, &Station)>()
            .iter(app.world())
            .map(|(entity, station)| (entity, station.position))
            .collect::<Vec<_>>();
        for _ in 0..2600 {
            app.update();
        }
        let world = app.world_mut();
        let mut stations = world.query::<&Station>();
        let positions = stations
            .iter(world)
            .map(|station| station.position)
            .collect::<Vec<_>>();
        assert!(
            positions.len() > 24,
            "City stopped at {} stations",
            positions.len()
        );
        for (index, point) in positions.iter().enumerate() {
            assert!(point.x.abs() <= 684. && point.y.abs() <= 396.);
            assert!(
                positions
                    .iter()
                    .skip(index + 1)
                    .all(|other| point.distance(*other) >= MIN_SPACING)
            );
        }
        for (entity, point) in original {
            assert_eq!(world.get::<Station>(entity).unwrap().position, point);
        }
        world
            .resource_mut::<NextState<GameState>>()
            .set(GameState::Paused);
        app.update();
        app.update();
        let frozen = app.world().resource::<GameClock>().elapsed;
        let world = app.world_mut();
        let count = world.query::<&Station>().iter(world).count();
        for _ in 0..128 {
            app.update();
        }
        let world = app.world_mut();
        assert_eq!(world.query::<&Station>().iter(world).count(), count);
        assert_eq!(world.resource::<GameClock>().elapsed, frozen);
    }
    #[test]
    fn rare_shapes_are_introduced_once_each_after_the_initial_growth() {
        let mut generator = CityGenerator::seeded(42);
        let mut existing = vec![
            Shape::Circle,
            Shape::Triangle,
            Shape::Square,
            Shape::Circle,
            Shape::Triangle,
            Shape::Circle,
            Shape::Circle,
        ];
        let mut seen = std::collections::HashSet::new();
        for _ in 0..90 {
            let Some(shape) = generator.resolve_shape(SpawnKind::Special, &existing) else {
                break;
            };
            if shape.is_special() {
                assert!(seen.insert(shape));
            }
            existing.push(shape);
        }
        assert_eq!(seen.len(), Shape::SPECIAL.len());
    }
    #[test]
    fn live_growth_introduces_special_stations_without_duplicate_special_types() {
        use bevy::{state::app::StatesPlugin, time::TimeUpdateStrategy};
        let mut app = App::new();
        app.add_plugins((
            crate::test_support::minimal_plugins(),
            StatesPlugin,
            crate::game::state::GameStatePlugin,
            StationsPlugin,
        ))
        .insert_resource(CityGenerator::seeded(42))
        .insert_state(crate::game::state::GameState::Playing)
        .insert_resource(TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_millis(250),
        ));
        for _ in 0..650 {
            app.update();
        }
        let world = app.world_mut();
        let mut query = world.query::<&Station>();
        let specials = query
            .iter(world)
            .filter(|s| s.shape.is_special())
            .map(|s| s.shape)
            .collect::<Vec<_>>();
        assert!(!specials.is_empty());
        assert_eq!(
            specials.len(),
            specials
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len()
        );
        for basic in Shape::BASIC {
            assert!(query.iter(world).any(|s| s.shape == basic));
        }
    }
}

#[cfg(test)]
mod replacement_tests;

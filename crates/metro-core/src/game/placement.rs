//! Bounded procedural placement with a spatial fallback for nearly full cities.
use crate::game::{
    maps::{
        CityMap,
        london::{OPENING_ORIGIN, REGIONS, WORLD_UNITS_PER_SOURCE, point},
    },
    random::Random,
    stations::{MIN_SPACING, STATION_RADIUS},
    terrain::Terrain,
};
use bevy::prelude::*;
use std::sync::LazyLock;

const LONDON_GRID: f32 = 50.;

struct LondonSite {
    cell: IVec2,
    position: Vec2,
    regions: [bool; REGIONS.len()],
    land: bool,
}

// Only the static polygons and clearance from the standard Thames are shared.
// Occupied stations, unlocked regions, spacing and the random stream remain local.
static LONDON_SITES: LazyLock<(Terrain, Vec<LondonSite>)> = LazyLock::new(|| {
    let terrain = CityMap::London.terrain();
    let mut min = Vec2::INFINITY;
    let mut max = Vec2::NEG_INFINITY;
    for &(x, y) in REGIONS.iter().flat_map(|region| region.outline) {
        min = min.min(Vec2::new(x, y));
        max = max.max(Vec2::new(x, y));
    }
    let first = (min / LONDON_GRID).ceil().as_ivec2();
    let last = (max / LONDON_GRID).floor().as_ivec2();
    let mut sites = Vec::new();
    for row in first.y..=last.y {
        for column in first.x..=last.x {
            let cell = IVec2::new(column, row);
            let source = cell.as_vec2() * LONDON_GRID;
            // The decoded London grid excludes this one interior lattice point.
            if source == Vec2::new(-650., -750.) {
                continue;
            }
            let position = point(source.x, source.y);
            let regions = std::array::from_fn(|i| REGIONS[i].contains(position));
            if regions.contains(&true) {
                sites.push(LondonSite {
                    cell,
                    position,
                    regions,
                    land: terrain.is_land(position, STATION_RADIUS + 8.),
                });
            }
        }
    }
    (terrain, sites)
});

/// Native CityArea.CreateStation samples the filtered 50-source-unit grid.
/// Weighted reservoir sampling gives the same region/type domain a bounded,
/// deterministic draw without materializing an unbounded candidate list.
pub(crate) fn find_london_position(
    random: &mut Random,
    occupied: &[(Vec2, crate::game::stations::Shape)],
    terrain: &Terrain,
    half_size: Vec2,
    shape: crate::game::stations::Shape,
    elapsed: f64,
) -> Option<Vec2> {
    use crate::game::state::DAY_SECONDS;
    if !half_size.is_finite() || half_size.min_element() <= 0. {
        return None;
    }
    let day = (elapsed / DAY_SECONDS) as u32;
    let weights = REGIONS
        .iter()
        .map(|region| region.weight(shape, day, occupied))
        .collect::<Vec<_>>();
    if weights.iter().all(|weight| *weight <= 0.) {
        return None;
    }
    // The 69-day interpolation approximates the shift from central to suburban spacing.
    let spread = ((elapsed / DAY_SECONDS - 1.) / 69.).clamp(0., 1.) as f32;
    let spacing = 90. - 40. * spread;
    let source_min = OPENING_ORIGIN - half_size / WORLD_UNITS_PER_SOURCE;
    let source_max = OPENING_ORIGIN + half_size / WORLD_UNITS_PER_SOURCE;
    let first = (source_min / LONDON_GRID).ceil().as_ivec2();
    let last = (source_max / LONDON_GRID).floor().as_ivec2();
    let (standard, sites) = &*LONDON_SITES;
    let standard = terrain.same_geometry(standard);
    let mut chosen = None;
    let mut total_weight = 0.;
    for site in sites {
        if site.cell.cmplt(first).any() || site.cell.cmpgt(last).any() {
            continue;
        }
        let weight = site
            .regions
            .iter()
            .zip(&weights)
            .filter(|(inside, _)| **inside)
            .map(|(_, weight)| *weight)
            .sum::<f32>();
        if weight > 0.
            && occupied
                .iter()
                .all(|(other, _)| other.distance_squared(site.position) >= spacing * spacing)
            && if standard {
                site.land
            } else {
                terrain.is_land(site.position, STATION_RADIUS + 8.)
            }
        {
            total_weight += weight;
            if random.unit() * total_weight < weight {
                chosen = Some(site.position);
            }
        }
    }
    chosen
}

#[cfg(test)]
fn valid(point: Vec2, occupied: &[Vec2], terrain: &Terrain) -> bool {
    valid_with_spacing(point, occupied, terrain, MIN_SPACING)
}
fn valid_with_spacing(point: Vec2, occupied: &[Vec2], terrain: &Terrain, spacing: f32) -> bool {
    occupied
        .iter()
        .all(|other| other.distance_squared(point) >= spacing * spacing)
        && terrain.is_land(point, STATION_RADIUS + 8.)
}
pub(crate) fn find_position(
    random: &mut Random,
    occupied: &[Vec2],
    terrain: &Terrain,
    half_size: Vec2,
) -> Option<Vec2> {
    find_position_where(random, occupied, terrain, half_size, MIN_SPACING, |_| true)
}
pub fn find_position_where(
    random: &mut Random,
    occupied: &[Vec2],
    terrain: &Terrain,
    half_size: Vec2,
    spacing: f32,
    accepts: impl Fn(Vec2) -> bool,
) -> Option<Vec2> {
    if !half_size.is_finite() || half_size.min_element() <= 0. {
        return None;
    }
    // Preserve the established random placement in the normal, sparse case.
    for _ in 0..256 {
        let point = Vec2::new(
            (random.unit() - 0.5) * 2. * half_size.x,
            (random.unit() - 0.5) * 2. * half_size.y,
        );
        if valid_with_spacing(point, occupied, terrain, spacing) && accepts(point) {
            return Some(point);
        }
    }
    // Sample the remaining pockets evenly; reservoir sampling avoids selecting
    // the first corner and bounds memory independently of the number of candidates.
    let mut chosen = None;
    let mut candidates = 0;
    for row in 0..=40 {
        for column in 0..=64 {
            let point = Vec2::new(
                (column as f32 / 32. - 1.) * half_size.x,
                (row as f32 / 20. - 1.) * half_size.y,
            );
            if valid_with_spacing(point, occupied, terrain, spacing) && accepts(point) {
                candidates += 1;
                if random.index(candidates) == 0 {
                    chosen = Some(point);
                }
            }
        }
    }
    chosen
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn london_sites_preserve_the_source_grid_draw_and_random_stream() {
        use crate::game::stations::Shape;
        let occupied = [(Vec2::ZERO, Shape::Triangle)];
        for terrain in [CityMap::London.terrain(), Terrain::default()] {
            for half in [Vec2::new(312., 128.), Vec2::splat(1100.)] {
                let mut reference = Random::seeded(8123);
                let mut actual = reference;
                let mut expected = None;
                let mut total = 0.;
                for row in -50..=50 {
                    for column in -50..=60 {
                        let p = point(column as f32 * 50., row as f32 * 50.);
                        if (column, row) == (-13, -15)
                            || p.abs().cmpgt(half).any()
                            || p.length_squared() < 90. * 90.
                        {
                            continue;
                        }
                        let weight = REGIONS
                            .iter()
                            .filter(|r| r.contains(p))
                            .map(|r| r.weight(Shape::Circle, 0, &occupied))
                            .sum::<f32>();
                        if weight > 0. && terrain.is_land(p, STATION_RADIUS + 8.) {
                            total += weight;
                            if reference.unit() * total < weight {
                                expected = Some(p);
                            }
                        }
                    }
                }
                assert_eq!(
                    find_london_position(&mut actual, &occupied, &terrain, half, Shape::Circle, 0.),
                    expected
                );
                assert_eq!(u64::from(reference), u64::from(actual));
            }
        }
    }

    #[test]
    fn spatial_fallback_finds_a_free_pocket_missed_by_all_random_attempts() {
        let terrain = Terrain::default();
        let mut occupied = (0..64)
            .map(|index| Vec2::from_angle(index as f32 / 64. * std::f32::consts::TAU) * 105.)
            .collect::<Vec<_>>();
        occupied.extend(
            (-10..=10)
                .flat_map(|x| (-10..=10).map(move |y| Vec2::new(x as f32 * 20., y as f32 * 20.)))
                .filter(|point| point.length() >= 105.),
        );
        let mut random = Random::seeded(42);
        for _ in 0..256 {
            let point = Vec2::new((random.unit() - 0.5) * 400., (random.unit() - 0.5) * 400.);
            assert!(!valid(point, &occupied, &terrain));
        }
        let position = find_position(
            &mut Random::seeded(42),
            &occupied,
            &terrain,
            Vec2::splat(200.),
        )
        .unwrap();
        assert!(position.length() < 10.);
        assert!(valid(position, &occupied, &terrain));
    }
    #[test]
    fn saturated_area_can_grow_again_after_expansion_without_reducing_spacing() {
        let mut random = Random::seeded(42);
        let occupied = [Vec2::ZERO];
        assert!(
            find_position(
                &mut random,
                &occupied,
                &Terrain::default(),
                Vec2::splat(40.)
            )
            .is_none()
        );
        let position = find_position(
            &mut random,
            &occupied,
            &Terrain::default(),
            Vec2::splat(200.),
        )
        .unwrap();
        assert!(position.length() >= MIN_SPACING);
        for bounds in [
            Vec2::ZERO,
            Vec2::splat(-1.),
            Vec2::new(f32::NAN, 200.),
            Vec2::splat(f32::INFINITY),
        ] {
            assert!(find_position(&mut random, &[], &Terrain::default(), bounds).is_none());
        }
    }
    #[test]
    fn every_expanded_city_can_exceed_twenty_four_stations_without_water_or_spacing_violations() {
        for map in crate::game::maps::CityMap::ALL {
            let terrain = map.terrain();
            let mut random = Random::seeded(42);
            let mut occupied = Vec::new();
            for _ in 0..100 {
                if let Some(point) =
                    find_position(&mut random, &occupied, &terrain, Vec2::new(684., 396.))
                {
                    assert!(point.x.abs() <= 684. && point.y.abs() <= 396.);
                    assert!(valid(point, &occupied, &terrain));
                    occupied.push(point);
                }
            }
            assert!(
                occupied.len() > 24,
                "Early growth stop on {map:?}: {}",
                occupied.len()
            );
        }
    }
}

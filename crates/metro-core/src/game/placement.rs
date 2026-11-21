//! Bounded procedural placement with a spatial fallback for nearly full cities.
use crate::game::{
    random::Random,
    stations::{MIN_SPACING, STATION_RADIUS},
    terrain::Terrain,
};
use bevy::prelude::*;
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
    use crate::game::{
        maps::london::{OPENING_ORIGIN, REGIONS, WORLD_UNITS_PER_SOURCE, point},
        state::DAY_SECONDS,
    };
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
    let weight_at = |point| {
        REGIONS
            .iter()
            .zip(&weights)
            .filter(|(region, _)| region.contains(point))
            .map(|(_, weight)| *weight)
            .sum::<f32>()
    };
    // The central/suburban bounds are declared native values. Their interpolation
    // remains local calibration pending a full native FilterPositions trace.
    let spread = ((elapsed / DAY_SECONDS - 1.) / 69.).clamp(0., 1.) as f32;
    let spacing = 90. - 40. * spread;
    let valid = |point: Vec2| {
        occupied
            .iter()
            .all(|(other, _)| other.distance_squared(point) >= spacing * spacing)
            && terrain.is_land(point, STATION_RADIUS + 8.)
    };
    let source_min = OPENING_ORIGIN - half_size / WORLD_UNITS_PER_SOURCE;
    let source_max = OPENING_ORIGIN + half_size / WORLD_UNITS_PER_SOURCE;
    let mut chosen = None;
    let mut total_weight = 0.;
    for row in (source_min.y / 50.).ceil() as i32..=(source_max.y / 50.).floor() as i32 {
        for column in (source_min.x / 50.).ceil() as i32..=(source_max.x / 50.).floor() as i32 {
            let source = Vec2::new(column as f32 * 50., row as f32 * 50.);
            // The decoded London grid excludes this one interior lattice point.
            // Rebuilding all eight polygon grids otherwise reproduces every row.
            if source == Vec2::new(-650., -750.) {
                continue;
            }
            let candidate = point(source.x, source.y);
            let weight = weight_at(candidate);
            if weight > 0. && valid(candidate) {
                total_weight += weight;
                if random.unit() * total_weight < weight {
                    chosen = Some(candidate);
                }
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
pub(crate) fn find_position_where(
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

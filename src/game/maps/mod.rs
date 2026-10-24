//! Selectable, hand-drawn river profiles. City outlines are schematic, not survey data.
use crate::game::terrain::{River, Terrain};
use bevy::prelude::*;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CityMap {
    #[default]
    Procedural,
    London,
    Paris,
}
/// Gameplay values associated with a city, independent of the selected preview.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrowthProfile {
    Standard,
    Dense,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CityRules {
    pub station_capacity: usize,
    pub initial_tunnels: usize,
    pub station_spacing: f32,
    pub passenger_scale: f32,
    pub growth: GrowthProfile,
}
impl CityRules {
    pub fn queue(self) -> crate::game::passengers::StationQueue {
        crate::game::passengers::StationQueue {
            capacity: self.station_capacity,
            ..default()
        }
    }
    pub fn description(self) -> String {
        format!(
            "Estações: {} passageiros · {} túneis iniciais",
            self.station_capacity, self.initial_tunnels
        )
    }
}
impl CityMap {
    pub fn rules(self) -> CityRules {
        match self {
            Self::Paris => CityRules {
                station_capacity: 4,
                initial_tunnels: 4,
                station_spacing: 75.,
                passenger_scale: 1.1,
                growth: GrowthProfile::Dense,
            },
            Self::London | Self::Procedural => CityRules {
                station_capacity: 6,
                initial_tunnels: 3,
                station_spacing: 100.,
                passenger_scale: 1.,
                growth: GrowthProfile::Standard,
            },
        }
    }

    pub const ALL: [Self; 3] = [Self::Procedural, Self::London, Self::Paris];
    pub fn name(self) -> &'static str {
        match self {
            Self::Procedural => "PROCEDURAL",
            Self::London => "LONDRES · TÂMISA",
            Self::Paris => "PARIS · SENA",
        }
    }
    pub fn next(self) -> Self {
        Self::ALL[(Self::ALL.iter().position(|city| *city == self).unwrap() + 1) % Self::ALL.len()]
    }
    pub fn previous(self) -> Self {
        Self::ALL[(Self::ALL.iter().position(|city| *city == self).unwrap() + Self::ALL.len() - 1)
            % Self::ALL.len()]
    }
    pub fn terrain(self) -> Terrain {
        match self {
            Self::Procedural => Terrain::river_map(),
            Self::London => london_terrain(),
            Self::Paris => paris_terrain(),
        }
    }
}

#[derive(Resource, Default, Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MapSelection {
    pub selected: CityMap,
    pub active: CityMap,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::stations::CityGenerator;
    use crate::game::stations::Shape;
    #[test]
    fn city_navigation_wraps_and_each_direction_reverses_the_other() {
        for city in CityMap::ALL {
            assert_eq!(city.next().previous(), city);
            assert_eq!(city.previous().next(), city);
        }
        assert_eq!(CityMap::Procedural.previous(), CityMap::Paris);
        assert_eq!(CityMap::Paris.next(), CityMap::Procedural);
    }
    #[test]
    fn every_map_has_ordered_banks_and_room_for_the_initial_city() {
        for map in CityMap::ALL {
            let terrain = map.terrain();
            let river = terrain.river.as_ref().unwrap();
            assert!(river.centers.iter().all(|point| point.is_finite()));
            if map == CityMap::Procedural {
                assert!(river.centers.windows(2).all(|p| p[0].x < p[1].x));
            }
            for seed in 0..32 {
                let mut generator = CityGenerator::seeded(seed);
                let mut occupied = Vec::new();
                for shape in Shape::BASIC {
                    let station = generator.next_station(&occupied, shape, &terrain).unwrap();
                    assert!(terrain.is_land(station.position, 22.));
                    occupied.push(station.position);
                }
            }
        }
    }
    #[test]
    fn selection_cycles_through_all_maps() {
        let mut map = CityMap::default();
        for expected in [CityMap::London, CityMap::Paris, CityMap::Procedural] {
            map = map.next();
            assert_eq!(map, expected);
        }
    }
}

fn london_terrain() -> Terrain {
    // Trace the visible Thames reaches in the official press screenshot.
    // The off-screen extensions and world scale remain our calibration.
    let knots = [
        (175., 6500.),
        (175., 500.),
        (416., 500.),
        (416., 301.),
        (648., 301.),
        (718., 371.),
        (787., 301.),
        (860., 301.),
        (860., 466.),
        (987., 466.),
        (987., 301.),
        (6500., 301.),
    ]
    .map(|(x, y)| Vec2::new(x - 512., 288. - y) * (800. / 576.));
    let (centers, ribbon) = crate::game::river_ribbon::sections(&knots, 28., 18.);
    Terrain {
        river: Some(River {
            centers,
            ribbon,
            half_width: 18.,
            widths: Vec::new(),
            islands: Vec::new(),
        }),
    }
}

fn paris_terrain() -> Terrain {
    // Coordinates in the identified 1200×675 Paris gameplay capture.
    let point = |x: f32, y: f32| Vec2::new(x - 600., 337.5 - y) * (800. / 675.);
    let inner = [
        (140., 7000.),
        (140., 416.),
        (209., 348.),
        (465., 348.),
        (608., 484.),
        (752., 484.),
        (7752., 7484.),
    ]
    .map(|(x, y)| point(x, y));
    let outer = [
        (79., 7000.),
        (79., 371.),
        (174., 273.),
        (774., 273.),
        (954., 453.),
        (954., 579.),
        (7954., 7579.),
    ]
    .map(|(x, y)| point(x, y));
    let (centers, ribbon) = crate::game::river_ribbon::between_banks(&inner, &outer, 14.);
    let islands = [
        vec![
            (548., 347.),
            (744., 347.),
            (744., 433.),
            (623., 433.),
            (548., 360.),
        ],
        vec![
            (795., 344.),
            (901., 466.),
            (901., 555.),
            (891., 555.),
            (795., 456.),
        ],
    ]
    .map(|outline| {
        crate::game::islands::Island {
            outline: outline.into_iter().map(|(x, y)| point(x, y)).collect(),
        }
        .rounded(8.)
    });
    Terrain {
        river: Some(River {
            centers,
            ribbon,
            half_width: 40.,
            widths: Vec::new(),
            islands: islands.to_vec(),
        }),
    }
}

#[cfg(test)]
mod rules_tests;

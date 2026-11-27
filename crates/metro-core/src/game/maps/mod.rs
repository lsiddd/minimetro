//! Selectable, hand-drawn river profiles. City outlines are schematic, not survey data.
use crate::game::terrain::{River, Terrain};
use bevy::prelude::*;
mod geography;
pub(crate) mod london;

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum CityMap {
    #[default]
    Procedural,
    London,
    Paris,
    NewYork,
    Lisbon,
    Osaka,
    Shanghai,
    Lagos,
}
impl std::str::FromStr for CityMap {
    type Err = serde::de::value::Error;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        use serde::{Deserialize, de::IntoDeserializer};
        Self::deserialize(value.into_deserializer())
    }
}

/// Gameplay values associated with a city, independent of the selected preview.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrowthProfile {
    Standard,
    London,
    Dense,
    Sprawling,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CityRules {
    pub station_capacity: usize,
    pub interchange_capacity: usize,
    pub initial_tunnels: usize,
    pub station_spacing: f32,
    pub passenger_scale: f32,
    pub growth: GrowthProfile,
    pub initial_lines: usize,
    pub maximum_lines: usize,
    pub initial_stations: &'static [crate::game::stations::Shape],
    pub maximum_squares: Option<u32>,
    pub square_island: Option<usize>,
    pub maximum_scale: f32,
}
impl CityRules {
    pub fn trains_per_line(self) -> usize {
        // Official Workshop guide: vanilla limit = 11 - city line count.
        11 - self.maximum_lines
    }
    pub fn queue(self) -> crate::game::passengers::StationQueue {
        crate::game::passengers::StationQueue {
            capacity: self.station_capacity,
            ..default()
        }
    }
    pub fn description(self) -> String {
        format!(
            "Estações: {} passageiros · {} túneis · {}/{} linhas",
            self.station_capacity, self.initial_tunnels, self.initial_lines, self.maximum_lines
        )
    }
}
impl CityMap {
    pub fn rules(self) -> CityRules {
        use crate::game::stations::Shape;
        let standard = CityRules {
            station_capacity: 6,
            interchange_capacity: 18,
            initial_tunnels: 3,
            station_spacing: 100.,
            passenger_scale: 1.,
            growth: GrowthProfile::Standard,
            initial_lines: 3,
            maximum_lines: 7,
            initial_stations: &Shape::BASIC,
            maximum_squares: None,
            square_island: None,
            maximum_scale: 1.8,
        };
        match self {
            Self::Paris => CityRules {
                station_capacity: 4,
                interchange_capacity: 12,
                initial_tunnels: 4,
                station_spacing: 75.,
                passenger_scale: 1.,
                growth: GrowthProfile::Dense,
                ..standard
            },
            Self::NewYork => CityRules {
                station_spacing: 90.,
                maximum_scale: 2.,
                ..standard
            },
            Self::Lisbon => CityRules {
                initial_tunnels: 2,
                initial_lines: 2,
                maximum_lines: 5,
                station_spacing: 95.,
                passenger_scale: 0.95,
                ..standard
            },
            Self::Osaka => CityRules {
                initial_tunnels: 4,
                station_spacing: 115.,
                growth: GrowthProfile::Sprawling,
                maximum_squares: Some(1),
                maximum_scale: 2.2,
                ..standard
            },
            Self::Shanghai => CityRules {
                initial_tunnels: 3,
                station_spacing: 85.,
                growth: GrowthProfile::Dense,
                passenger_scale: 1.15,
                initial_stations: &[
                    Shape::Circle,
                    Shape::Triangle,
                    Shape::Square,
                    Shape::Circle,
                    Shape::Triangle,
                ],
                maximum_scale: 2.,
                ..standard
            },
            Self::Lagos => CityRules {
                initial_tunnels: 4,
                station_spacing: 95.,
                passenger_scale: 1.05,
                square_island: Some(0),
                initial_stations: &[Shape::Square, Shape::Circle, Shape::Triangle],
                maximum_scale: 2.,
                ..standard
            },
            Self::London => CityRules {
                growth: GrowthProfile::London,
                station_spacing: 90.,
                maximum_scale: 2.4,
                initial_stations: &[Shape::Square, Shape::Circle, Shape::Triangle],
                ..standard
            },
            Self::Procedural => standard,
        }
    }

    pub const COUNT: usize = 8;
    // Keep the original order: preferences use these stable record slots.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Procedural,
        Self::London,
        Self::Paris,
        Self::NewYork,
        Self::Lisbon,
        Self::Osaka,
        Self::Shanghai,
        Self::Lagos,
    ];
    pub fn index(self) -> usize {
        Self::ALL.iter().position(|city| *city == self).unwrap()
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Procedural => "PROCEDURAL",
            Self::London => "LONDRES · TÂMISA",
            Self::Paris => "PARIS · SENA",
            Self::NewYork => "NOVA YORK",
            Self::Lisbon => "LISBOA · TEJO",
            Self::Osaka => "OSAKA",
            Self::Shanghai => "XANGAI · HUANGPU",
            Self::Lagos => "LAGOS",
        }
    }
    pub fn country(self) -> &'static str {
        match self {
            Self::Procedural => "Mapa gerado",
            Self::London => "Inglaterra",
            Self::Paris => "França",
            Self::NewYork => "Estados Unidos",
            Self::Lisbon => "Portugal",
            Self::Osaka => "Japão",
            Self::Shanghai => "China",
            Self::Lagos => "Nigéria",
        }
    }
    pub fn rule_hint(self) -> &'static str {
        match self {
            Self::Paris => "Estações menores e próximas. A cidade cresce mais rápido.",
            Self::NewYork => "Conecte Manhattan às duas margens.",
            Self::Lisbon => "Comece com duas linhas e expanda até cinco.",
            Self::Osaka => "A cidade gera apenas um quadrado durante a partida.",
            Self::Shanghai => "Comece com cinco estações numa cidade de alta demanda.",
            Self::Lagos => "Os quadrados surgem sempre na mesma ilha.",
            _ => "Leve cada passageiro até uma estação do mesmo formato.",
        }
    }
    pub fn allows_station(
        self,
        shape: crate::game::stations::Shape,
        point: Vec2,
        terrain: &Terrain,
    ) -> bool {
        if shape == crate::game::stations::Shape::Square
            && let Some(index) = self.rules().square_island
        {
            return terrain
                .river
                .as_ref()
                .and_then(|river| river.islands.get(index))
                .is_some_and(|island| island.contains(point));
        }
        true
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
            Self::NewYork => geography::new_york(),
            Self::Lisbon => geography::lisbon(),
            Self::Osaka => geography::osaka(),
            Self::Shanghai => geography::shanghai(),
            Self::Lagos => geography::lagos(),
        }
    }
}

#[derive(Resource, Default, Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MapSelection {
    pub selected: CityMap,
    pub active: CityMap,
}

fn london_terrain() -> Terrain {
    london::terrain()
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
mod tests {
    use super::*;
    use crate::game::stations::CityGenerator;
    #[test]
    fn city_navigation_wraps_and_each_direction_reverses_the_other() {
        for city in CityMap::ALL {
            assert_eq!(city.next().previous(), city);
            assert_eq!(city.previous().next(), city);
        }
        assert_eq!(CityMap::Procedural.previous(), CityMap::Lagos);
        assert_eq!(CityMap::Lagos.next(), CityMap::Procedural);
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
                for &shape in map.rules().initial_stations {
                    let station = generator
                        .next_station_for_city(
                            &occupied,
                            shape,
                            &terrain,
                            Vec2::new(380., 220.),
                            map,
                        )
                        .unwrap();
                    assert!(
                        terrain
                            .is_land(station.position, crate::game::stations::STATION_RADIUS + 8.)
                    );
                    assert!(map.allows_station(shape, station.position, &terrain));
                    occupied.push(station.position);
                }
            }
        }
    }
    #[test]
    fn selection_cycles_through_all_maps() {
        let mut map = CityMap::default();
        for expected in CityMap::ALL
            .into_iter()
            .skip(1)
            .chain([CityMap::Procedural])
        {
            map = map.next();
            assert_eq!(map, expected);
        }
    }
}

//! London geometry and region rules decoded from the versioned audit reference.
//! Coordinates are normalized once; rendering, tunnels and placement share them.
use crate::game::stations::Shape;
use bevy::prelude::*;

/// Spatial conversion preserves the previously calibrated 65-unit/s cruise.
pub(crate) const WORLD_UNITS_PER_SOURCE: f32 = 0.5;
/// Opening-camera origin fitted to the Thames U bend and horizontal reach in
/// original-london-start.png (2340×1080). Later camera origins remain unmeasured.
pub(crate) const OPENING_ORIGIN: Vec2 = Vec2::new(596.75, -208.);
pub(crate) fn point(x: f32, y: f32) -> Vec2 {
    (Vec2::new(x, y) - OPENING_ORIGIN) * WORLD_UNITS_PER_SOURCE
}
#[derive(Clone, Copy)]
pub(crate) struct SpawnRule {
    pub mask: u16,
    pub weight: f32,
    pub maximum: i32,
    pub active_day: i32,
}
pub(crate) struct Region {
    pub outline: &'static [(f32, f32)],
    pub density: f32,
    pub spawns: &'static [SpawnRule],
}
impl Region {
    pub(crate) fn contains(&self, world: Vec2) -> bool {
        let p = world / WORLD_UNITS_PER_SOURCE + OPENING_ORIGIN;
        let mut inside = false;
        for (a, b) in self.outline.iter().zip(self.outline.iter().cycle().skip(1)) {
            let a = Vec2::new(a.0, a.1);
            let b = Vec2::new(b.0, b.1);
            if (a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x {
                inside = !inside;
            }
        }
        inside
    }
    pub(crate) fn weight(&self, shape: Shape, day: u32, occupied: &[(Vec2, Shape)]) -> f32 {
        let mask = shape_mask(shape);
        self.spawns
            .iter()
            .find(|spawn| spawn.mask & mask != 0)
            .map_or(0., |spawn| {
                if spawn.active_day >= 0 && day < spawn.active_day as u32 {
                    return 0.;
                }
                if spawn.maximum >= 0
                    && occupied
                        .iter()
                        .filter(|(point, existing)| {
                            self.contains(*point) && shape_mask(*existing) & spawn.mask != 0
                        })
                        .count()
                        >= spawn.maximum as usize
                {
                    return 0.;
                }
                self.density * spawn.weight
            })
    }
}
pub(crate) const fn shape_mask(shape: Shape) -> u16 {
    match shape {
        Shape::Circle => 1,
        Shape::Triangle => 2,
        Shape::Square => 4,
        Shape::Cross => 8,
        Shape::Diamond => 16,
        Shape::Egg => 32,
        Shape::Gem => 64,
        Shape::Pentagon => 128,
        Shape::Star => 256,
        Shape::Wedge => 512,
    }
}
pub(crate) const SPECIAL_ORDER: [Shape; 5] = [
    Shape::Pentagon,
    Shape::Diamond,
    Shape::Star,
    Shape::Cross,
    Shape::Wedge,
];
pub(crate) const REGIONS: &[Region] = &[
    Region {
        outline: &[
            (26., -918.),
            (26., -568.),
            (276., -568.),
            (276., -368.),
            (436., -368.),
            (436., -148.),
            (606., -308.),
            (1526., -308.),
            (1526., -918.),
        ],
        density: 1.25,
        spawns: &[
            SpawnRule {
                mask: 1,
                weight: 1.,
                maximum: -1,
                active_day: -1,
            },
            SpawnRule {
                mask: 2,
                weight: 0.2,
                maximum: -1,
                active_day: -1,
            },
            SpawnRule {
                mask: 1016,
                weight: 0.5,
                maximum: 2,
                active_day: -1,
            },
        ],
    },
    Region {
        outline: &[
            (-1274., -918.),
            (-1274., -638.),
            (-824., -638.),
            (-824., -418.),
            (-454., -418.),
            (-454., -568.),
            (26., -568.),
            (26., -918.),
        ],
        density: 1.25,
        spawns: &[
            SpawnRule {
                mask: 1,
                weight: 1.,
                maximum: -1,
                active_day: -1,
            },
            SpawnRule {
                mask: 2,
                weight: 0.1,
                maximum: -1,
                active_day: -1,
            },
        ],
    },
    Region {
        outline: &[
            (-454., -568.),
            (-454., -158.),
            (-424., -118.),
            (-194., -118.),
            (-54., -268.),
            (76., -138.),
            (116., -138.),
            (116., -368.),
            (276., -368.),
            (276., -568.),
        ],
        density: 0.952_381,
        spawns: &[
            SpawnRule {
                mask: 2,
                weight: 1.,
                maximum: -1,
                active_day: -1,
            },
            SpawnRule {
                mask: 1,
                weight: 0.2,
                maximum: -1,
                active_day: -1,
            },
        ],
    },
    Region {
        outline: &[
            (-54., -68.),
            (-54., 382.),
            (876., 382.),
            (876., -168.),
            (666., -168.),
            (466., 32.),
            (326., 32.),
            (326., -258.),
            (226., -258.),
            (226., 32.),
            (26., 32.),
        ],
        density: 1.,
        spawns: &[
            SpawnRule {
                mask: 1,
                weight: 1.,
                maximum: -1,
                active_day: -1,
            },
            SpawnRule {
                mask: 2,
                weight: 0.75,
                maximum: -1,
                active_day: -1,
            },
            SpawnRule {
                mask: 4,
                weight: 0.2,
                maximum: -1,
                active_day: -1,
            },
            SpawnRule {
                mask: 1016,
                weight: 0.5,
                maximum: 1,
                active_day: -1,
            },
        ],
    },
    Region {
        outline: &[
            (76., 382.),
            (76., 1232.),
            (1521.9854, 1229.2107),
            (1526., -168.),
            (876., -168.),
            (876., 382.),
        ],
        density: 1.25,
        spawns: &[
            SpawnRule {
                mask: 1,
                weight: 1.,
                maximum: -1,
                active_day: -1,
            },
            SpawnRule {
                mask: 2,
                weight: 0.5,
                maximum: -1,
                active_day: -1,
            },
            SpawnRule {
                mask: 1016,
                weight: 1.,
                maximum: 1,
                active_day: -1,
            },
        ],
    },
    Region {
        outline: &[(-1374., 382.), (-1374., 1232.), (76., 1232.), (76., 382.)],
        density: 1.3333334,
        spawns: &[
            SpawnRule {
                mask: 1,
                weight: 1.,
                maximum: -1,
                active_day: -1,
            },
            SpawnRule {
                mask: 2,
                weight: 0.5,
                maximum: -1,
                active_day: -1,
            },
            SpawnRule {
                mask: 1016,
                weight: 1.,
                maximum: 1,
                active_day: -1,
            },
        ],
    },
    Region {
        outline: &[
            (-1374., -118.),
            (-1254., -248.),
            (-1254., -518.),
            (-954., -518.),
            (-954., -278.),
            (-594., -278.),
            (-594., 382.),
            (-1374., 382.),
        ],
        density: 0.909_090_9,
        spawns: &[
            SpawnRule {
                mask: 1,
                weight: 0.2,
                maximum: -1,
                active_day: -1,
            },
            SpawnRule {
                mask: 2,
                weight: 1.,
                maximum: -1,
                active_day: -1,
            },
            SpawnRule {
                mask: 4,
                weight: 0.4,
                maximum: -1,
                active_day: -1,
            },
            SpawnRule {
                mask: 1016,
                weight: 0.5,
                maximum: 1,
                active_day: -1,
            },
        ],
    },
    Region {
        outline: &[
            (-594., -78.),
            (-594., 382.),
            (-54., 382.),
            (-54., -68.),
            (-144., 22.),
            (-504., 22.),
        ],
        density: 0.86956525,
        spawns: &[
            SpawnRule {
                mask: 4,
                weight: 1.,
                maximum: -1,
                active_day: -1,
            },
            SpawnRule {
                mask: 2,
                weight: 0.4,
                maximum: -1,
                active_day: -1,
            },
            SpawnRule {
                mask: 1016,
                weight: 0.75,
                maximum: 1,
                active_day: -1,
            },
        ],
    },
];

pub(super) fn terrain() -> crate::game::terrain::Terrain {
    // All vertices of the non-transitional Thames channel. The two other paths
    // in the city stream are marked transitional and belong to menu scenery.
    let north = [
        (-4874., -228.),
        (-2694., -228.),
        (-2434., -488.),
        (-1714., -488.),
        (-1714., -298.),
        (-1594., -178.),
        (-1384., -178.),
        (-1294., -268.),
        (-1294., -558.),
        (-914., -558.),
        (-914., -338.),
        (-544., -338.),
        (-544., -98.),
        (-474., -28.),
        (-164., -28.),
        (-54., -138.),
        (56., -28.),
        (196., -28.),
        (196., -288.),
        (356., -288.),
        (356., -28.),
        (466., -28.),
        (646., -208.),
        (2726., -208.),
    ]
    .map(|(x, y)| point(x, y));
    let south = [
        (-4874., -268.),
        (-2714., -268.),
        (-2454., -528.),
        (-1674., -528.),
        (-1674., -318.),
        (-1574., -218.),
        (-1404., -218.),
        (-1334., -288.),
        (-1334., -598.),
        (-874., -598.),
        (-874., -378.),
        (-504., -378.),
        (-504., -118.),
        (-454., -68.),
        (-184., -68.),
        (-54., -198.),
        (76., -68.),
        (156., -68.),
        (156., -328.),
        (396., -328.),
        (396., -68.),
        (446., -68.),
        (626., -248.),
        (2726., -248.),
    ]
    .map(|(x, y)| point(x, y));
    let (centers, ribbon) = crate::game::river_ribbon::between_banks(&north, &south, 12.);
    crate::game::terrain::Terrain {
        river: Some(crate::game::terrain::River {
            centers,
            ribbon,
            half_width: 10.,
            widths: Vec::new(),
            islands: Vec::new(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn region_weights_and_combined_special_limits_match_the_decoded_london_records() {
        let south_east = point(1000., -700.);
        let region = &REGIONS[0];
        assert!(region.contains(south_east));
        assert_eq!(region.weight(Shape::Circle, 0, &[]), 1.25);
        assert_eq!(region.weight(Shape::Triangle, 0, &[]), 0.25);
        assert_eq!(region.weight(Shape::Square, 0, &[]), 0.);
        assert_eq!(region.weight(Shape::Pentagon, 0, &[]), 0.625);
        assert_eq!(
            region.weight(
                Shape::Diamond,
                0,
                &[(south_east, Shape::Pentagon), (south_east, Shape::Star)]
            ),
            0.
        );
        let inside_u = point(276., -168.);
        assert!(REGIONS[3].contains(inside_u));
        assert_eq!(REGIONS[3].weight(Shape::Square, 0, &[]), 0.2);
    }
    #[test]
    fn main_thames_channel_keeps_its_registered_reaches_and_shared_logical_banks() {
        let terrain = terrain();
        let river = terrain.river.unwrap();
        for source in [
            (276., -308.),
            (176., -168.),
            (376., -168.),
            (1000., -228.),
            (-1100., -578.),
        ] {
            assert!(
                river.contains(point(source.0, source.1)),
                "missing source channel {source:?}"
            );
        }
        assert!(river.is_land(point(276., -168.), 30.));
        assert!(river.is_land(point(1000., -100.), 30.));
    }
}

//! Station agendas transcribed from StationDatabase.Load (Android 2.57.2).
//! The historical destination filter remains for cities not calibrated in this audit.

use crate::game::stations::Shape;
/// Triangle demand follows the developer's documented circle/star/pentagon rule.
/// Other origins retain their existing profile pending verified per-shape rates.
pub(super) fn allows(origin: Shape, destination: Shape) -> bool {
    origin != destination
        && (origin != Shape::Triangle
            || matches!(destination, Shape::Circle | Shape::Star | Shape::Pentagon))
}

/// One count is spread on a two-game-hour lattice. A fractional count is sampled
/// once when the station builds its agenda, never once per render frame.
#[derive(Debug, Clone, Copy)]
pub(super) struct AgendaEntry {
    pub hour: u8,
    pub days: u8,
    pub destination: Shape,
    pub count: f32,
}
pub(super) fn agenda(origin: Shape) -> &'static [AgendaEntry] {
    use Shape::*;
    match origin {
        Circle => &[
            AgendaEntry {
                hour: 7,
                days: 31,
                destination: Square,
                count: 1.,
            },
            AgendaEntry {
                hour: 16,
                days: 127,
                destination: Triangle,
                count: 1.,
            },
            AgendaEntry {
                hour: 11,
                days: 96,
                destination: Triangle,
                count: 0.75,
            },
            AgendaEntry {
                hour: 10,
                days: 127,
                destination: Cross,
                count: 0.25,
            },
            AgendaEntry {
                hour: 14,
                days: 96,
                destination: Wedge,
                count: 0.5,
            },
            AgendaEntry {
                hour: 9,
                days: 96,
                destination: Star,
                count: 0.25,
            },
            AgendaEntry {
                hour: 11,
                days: 96,
                destination: Diamond,
                count: 0.25,
            },
            AgendaEntry {
                hour: 9,
                days: 96,
                destination: Gem,
                count: 0.2,
            },
            AgendaEntry {
                hour: 13,
                days: 96,
                destination: Gem,
                count: 0.2,
            },
            AgendaEntry {
                hour: 15,
                days: 96,
                destination: Egg,
                count: 0.4,
            },
        ],
        Triangle => &[
            AgendaEntry {
                hour: 18,
                days: 127,
                destination: Circle,
                count: 1.,
            },
            AgendaEntry {
                hour: 15,
                days: 96,
                destination: Circle,
                count: 0.75,
            },
            AgendaEntry {
                hour: 15,
                days: 96,
                destination: Star,
                count: 0.25,
            },
            AgendaEntry {
                hour: 9,
                days: 96,
                destination: Pentagon,
                count: 0.25,
            },
        ],
        Square => &[
            AgendaEntry {
                hour: 17,
                days: 31,
                destination: Circle,
                count: 1.,
            },
            AgendaEntry {
                hour: 12,
                days: 31,
                destination: Triangle,
                count: 0.5,
            },
            AgendaEntry {
                hour: 10,
                days: 31,
                destination: Diamond,
                count: 0.25,
            },
            AgendaEntry {
                hour: 13,
                days: 31,
                destination: Pentagon,
                count: 0.25,
            },
            AgendaEntry {
                hour: 11,
                days: 31,
                destination: Gem,
                count: 0.1,
            },
        ],
        Pentagon => &[
            AgendaEntry {
                hour: 9,
                days: 31,
                destination: Triangle,
                count: 0.25,
            },
            AgendaEntry {
                hour: 14,
                days: 31,
                destination: Square,
                count: 0.25,
            },
        ],
        Diamond => &[AgendaEntry {
            hour: 10,
            days: 31,
            destination: Square,
            count: 0.5,
        }],
        Star => &[
            AgendaEntry {
                hour: 12,
                days: 31,
                destination: Triangle,
                count: 0.5,
            },
            AgendaEntry {
                hour: 15,
                days: 96,
                destination: Circle,
                count: 0.5,
            },
        ],
        Cross => &[
            AgendaEntry {
                hour: 4,
                days: 127,
                destination: Circle,
                count: 0.25,
            },
            AgendaEntry {
                hour: 16,
                days: 127,
                destination: Circle,
                count: 0.25,
            },
        ],
        Wedge => &[
            AgendaEntry {
                hour: 8,
                days: 127,
                destination: Circle,
                count: 0.25,
            },
            AgendaEntry {
                hour: 16,
                days: 127,
                destination: Circle,
                count: 0.25,
            },
            AgendaEntry {
                hour: 13,
                days: 96,
                destination: Circle,
                count: 0.5,
            },
        ],
        Gem => &[
            AgendaEntry {
                hour: 14,
                days: 31,
                destination: Square,
                count: 0.1,
            },
            AgendaEntry {
                hour: 20,
                days: 96,
                destination: Circle,
                count: 0.4,
            },
        ],
        Egg => &[AgendaEntry {
            hour: 21,
            days: 96,
            destination: Circle,
            count: 2.,
        }],
    }
}

/// Clock.Tension: weekly growth saturates after 24 weeks; only weekdays add
/// the within-week increment (Clock ctor 0x115a728, Tension 0x115ae48).
pub(super) fn tension(day: u32, scale: f32) -> f32 {
    let week = (day / 7).min(24);
    let weekday = day % 7;
    1. + scale
        * (0.2 * week as f32
            + if weekday < 5 {
                0.06 * weekday as f32
            } else {
                0.
            })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn triangles_only_generate_the_three_documented_destination_types() {
        let allowed = Shape::ALL
            .into_iter()
            .filter(|shape| allows(Shape::Triangle, *shape))
            .collect::<Vec<_>>();
        assert_eq!(allowed, vec![Shape::Circle, Shape::Pentagon, Shape::Star]);
        for shape in Shape::ALL {
            assert!(!allows(shape, shape));
        }
    }
}

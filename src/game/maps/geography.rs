//! Authored schematic geography, extended beyond the final playable camera bounds.
//! These profiles capture geographic obstacles; they are not traced commercial assets.
use crate::game::{
    islands::Island,
    terrain::{River, Terrain},
};
use bevy::prelude::*;

fn river(points: &[(f32, f32)], width: f32, islands: Vec<Island>) -> Terrain {
    let knots = points
        .iter()
        .map(|&(x, y)| Vec2::new(x, y))
        .collect::<Vec<_>>();
    let (centers, ribbon) = crate::game::river_ribbon::sections(&knots, 28., width);
    Terrain {
        river: Some(River {
            centers,
            ribbon,
            half_width: width,
            widths: Vec::new(),
            islands,
        }),
    }
}
fn island(points: &[(f32, f32)]) -> Island {
    Island {
        outline: points.iter().map(|&(x, y)| Vec2::new(x, y)).collect(),
    }
    .rounded(12.)
}
pub(super) fn new_york() -> Terrain {
    // Manhattan separates the Hudson and East River channels.
    river(
        &[
            (-1800., -6000.),
            (-160., -440.),
            (40., -80.),
            (240., 400.),
            (2200., 6000.),
        ],
        185.,
        vec![island(&[
            (-115., -190.),
            (-25., -170.),
            (305., 630.),
            (215., 630.),
        ])],
    )
}
pub(super) fn lisbon() -> Terrain {
    // Wide Tagus estuary, with its northern shore stepping into the city.
    let inner = [
        Vec2::new(-6000., -180.),
        Vec2::new(-360., -180.),
        Vec2::new(-150., -75.),
        Vec2::new(100., -75.),
        Vec2::new(350., -160.),
        Vec2::new(6000., -160.),
    ];
    let outer = inner.map(|point| point - Vec2::Y * 160.);
    let (centers, ribbon) = crate::game::river_ribbon::between_banks(&inner, &outer, 22.);
    Terrain {
        river: Some(River {
            centers,
            ribbon,
            half_width: 80.,
            widths: Vec::new(),
            islands: Vec::new(),
        }),
    }
}
pub(super) fn osaka() -> Terrain {
    river(
        &[
            (-6000., 220.),
            (-340., 220.),
            (-160., 40.),
            (100., 40.),
            (300., -160.),
            (6000., -160.),
        ],
        24.,
        Vec::new(),
    )
}
pub(super) fn shanghai() -> Terrain {
    river(
        &[
            (-250., -6000.),
            (-250., -240.),
            (-80., -70.),
            (140., -70.),
            (260., 50.),
            (260., 250.),
            (80., 430.),
            (80., 6000.),
        ],
        38.,
        Vec::new(),
    )
}
pub(super) fn lagos() -> Terrain {
    // The first island is the single permitted region for naturally spawned squares.
    river(
        &[
            (-6000., -70.),
            (-400., -70.),
            (-150., -25.),
            (200., -25.),
            (460., -100.),
            (6000., -100.),
        ],
        140.,
        vec![island(&[
            (20., -105.),
            (290., -105.),
            (340., -50.),
            (275., 65.),
            (60., 65.),
            (5., -10.),
        ])],
    )
}

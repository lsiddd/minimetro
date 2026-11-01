//! Schematic coastlines calibrated against the city images in the Mini Metro wiki.
//! Rendering, station placement and tunnel accounting share these bank profiles.
use crate::game::{
    islands::Island,
    terrain::{River, Terrain},
};
use bevy::prelude::*;
fn banks(a: &[(f32, f32)], b: &[(f32, f32)], islands: Vec<Island>) -> Terrain {
    let points = |bank: &[(f32, f32)]| {
        bank.iter()
            .map(|&(x, y)| Vec2::new(x, y))
            .collect::<Vec<_>>()
    };
    let (centers, ribbon) = crate::game::river_ribbon::between_banks(&points(a), &points(b), 12.);
    Terrain {
        river: Some(River {
            centers,
            ribbon,
            half_width: 20.,
            widths: Vec::new(),
            islands,
        }),
    }
}
fn island(points: &[(f32, f32)]) -> Island {
    Island {
        outline: points.iter().map(|&(x, y)| Vec2::new(x, y)).collect(),
    }
    .rounded(8.)
}
pub(super) fn new_york() -> Terrain {
    // Hudson to the west, East River to the east; Manhattan tapers into the harbour.
    banks(
        &[
            (-210., 6000.),
            (-210., 350.),
            (-190., 170.),
            (-185., -90.),
            (-150., -240.),
            (-85., -400.),
            (-250., -6000.),
        ],
        &[
            (360., 6000.),
            (360., 360.),
            (270., 280.),
            (160., 260.),
            (140., 140.),
            (165., 20.),
            (150., -100.),
            (100., -270.),
            (60., -400.),
            (400., -6000.),
        ],
        vec![
            island(&[
                (-135., 650.),
                (120., 650.),
                (110., 260.),
                (80., 50.),
                (65., -150.),
                (20., -280.),
                (-20., -310.),
                (-85., -210.),
                (-130., -50.),
            ]),
            island(&[(112., 160.), (125., 150.), (124., -20.), (112., -30.)]),
            island(&[
                (10., -350.),
                (40., -345.),
                (55., -375.),
                (30., -400.),
                (5., -385.),
            ]),
        ],
    )
}
pub(super) fn lisbon() -> Terrain {
    // Tagus estuary opens south of the city and curves up along the eastern shore.
    banks(
        &[
            (-6000., -220.),
            (-400., -220.),
            (-200., -230.),
            (100., -230.),
            (230., -200.),
            (330., -110.),
            (500., 30.),
            (6000., 30.),
        ],
        &[
            (-6000., -6000.),
            (-400., -6000.),
            (-200., -6000.),
            (100., -6000.),
            (230., -6000.),
            (330., -6000.),
            (500., -6000.),
            (6000., -6000.),
        ],
        vec![],
    )
}
pub(super) fn osaka() -> Terrain {
    // Yodo estuary and the port occupy the west; the main city stays to the east.
    banks(
        &[
            (250., 6000.),
            (250., 470.),
            (20., 300.),
            (-240., 180.),
            (-500., 80.),
            (-550., -6000.),
        ],
        &[
            (330., 6000.),
            (330., 470.),
            (70., 270.),
            (-180., 150.),
            (-340., 90.),
            (-320., 20.),
            (-170., 70.),
            (-210., 10.),
            (-280., -30.),
            (-210., -80.),
            (-190., -180.),
            (-140., -230.),
            (-260., -250.),
            (-220., -330.),
            (-150., -350.),
            (-150., -6000.),
        ],
        vec![
            island(&[(-420., 80.), (-355., 50.), (-370., -30.), (-440., -20.)]),
            island(&[(-300., -80.), (-260., -55.), (-235., -85.), (-265., -110.)]),
            island(&[
                (-470., -190.),
                (-350., -160.),
                (-300., -240.),
                (-390., -290.),
                (-470., -270.),
            ]),
        ],
    )
}
pub(super) fn shanghai() -> Terrain {
    let knots = [
        (-6000., -310.),
        (-120., -310.),
        (0., -200.),
        (200., -200.),
        (300., -100.),
        (300., 90.),
        (260., 130.),
        (300., 170.),
        (6000., 170.),
    ]
    .map(|(x, y)| Vec2::new(x, y));
    let (centers, ribbon) = crate::game::river_ribbon::sections(&knots, 18., 22.);
    Terrain {
        river: Some(River {
            centers,
            ribbon,
            half_width: 22.,
            widths: vec![],
            islands: vec![],
        }),
    }
}
pub(super) fn lagos() -> Terrain {
    // Lagos Island remains the first island: the map's square-station rule uses it.
    banks(
        &[
            (430., 6000.),
            (430., 300.),
            (300., 170.),
            (300., 40.),
            (150., -100.),
            (100., -130.),
            (100., -230.),
            (300., -450.),
            (300., -6000.),
        ],
        &[
            (800., 6000.),
            (800., 300.),
            (760., 170.),
            (650., 40.),
            (550., -110.),
            (500., -200.),
            (550., -310.),
            (700., -450.),
            (700., -6000.),
        ],
        vec![island(&[
            (220., -155.),
            (340., -150.),
            (430., -240.),
            (400., -325.),
            (315., -320.),
            (210., -225.),
        ])],
    )
}

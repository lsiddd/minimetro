//! Repeatable CPU diagnostics for warm geometry queries and routing rebuilds.
//! Run the same build profile before/after a change; this does not measure rendered FPS.
use bevy::prelude::*;
use mini_metro::game::{network::Network, pathfinding::Routing, stations::Shape, tracks};
use std::{hint::black_box, time::Instant};

fn measure(name: &str, iterations: usize, mut workload: impl FnMut()) {
    workload();
    let mut samples = Vec::new();
    for _ in 0..7 {
        let start = Instant::now();
        for _ in 0..iterations {
            workload();
        }
        samples.push(start.elapsed().as_secs_f64() * 1e6 / iterations as f64);
    }
    samples.sort_by(f64::total_cmp);
    println!(
        "{name}: {:.2} us/iteration (median of 7 samples)",
        samples[3]
    );
}

pub fn scenario_main() {
    let stations = (0..36)
        .map(|index| {
            (
                Entity::from_bits(index + 1),
                Shape::BASIC[index as usize % 3],
                Vec2::new((index % 6) as f32 * 100., (index / 6) as f32 * 100.),
            )
        })
        .collect::<Vec<_>>();
    let mut network = Network::default();
    network.unlocked = 7;
    for (line, route) in network.lines.iter_mut().enumerate() {
        route.stops = (0..8)
            .map(|stop| stations[(line * 4 + stop) % 36].0)
            .collect();
        route.closed = true;
    }
    let positions = stations
        .iter()
        .map(|(entity, _, point)| (*entity, *point))
        .collect::<std::collections::HashMap<_, _>>();
    let edges = network
        .lines
        .iter()
        .enumerate()
        .flat_map(|(line, route)| {
            (0..route.stops.len()).map(move |index| {
                (
                    line,
                    route.stops[index],
                    route.stops[(index + 1) % route.stops.len()],
                )
            })
        })
        .collect::<Vec<_>>();
    println!("36 stations, 7 loops, 56 directed edges; cached layout, current build profile");
    measure("56 owned track queries", 200, || {
        for &(line, from, to) in &edges {
            black_box(
                tracks::path_for(&network, line, from, to, |entity| {
                    positions.get(&entity).copied()
                })
                .unwrap(),
            );
        }
    });
    measure("routing rebuild", 50, || {
        let routing = Routing::build(&network, &stations);
        assert!(routing.cost(stations[0].0, Shape::Square).is_finite());
        black_box(routing);
    });
}

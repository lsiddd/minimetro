//! Repeatable CPU diagnostics for the fixed-tick ID boundary and full simulator.
//! These timings describe the current build profile, never graphical FPS.
use bevy::prelude::*;
use mini_metro::{
    application::agent::Simulator,
    game::{
        commands::sync_object_ids,
        maps::CityMap,
        modes::GameMode,
        stations::{Shape, Station},
    },
};
use std::{hint::black_box, time::Instant};

fn measure(name: &str, iterations: usize, mut work: impl FnMut()) {
    work();
    let mut samples = Vec::new();
    for _ in 0..7 {
        let started = Instant::now();
        for _ in 0..iterations {
            work();
        }
        samples.push(started.elapsed().as_secs_f64() * 1e6 / iterations as f64);
    }
    samples.sort_by(f64::total_cmp);
    println!("{name}: {:.2} us/iteration (median of 7)", samples[3]);
}

pub fn scenario_main() {
    for count in [36, 1024] {
        let mut world = World::new();
        for index in 0..count {
            world.spawn(Station {
                shape: Shape::BASIC[index % 3],
                position: Vec2::new((index % 32) as f32 * 50., (index / 32) as f32 * 50.),
            });
        }
        sync_object_ids(&mut world);
        measure(
            &format!("sync IDs, {count} established stations"),
            1000,
            || {
                sync_object_ids(black_box(&mut world));
            },
        );
    }
    measure("construct and run 600 creative fixed ticks", 3, || {
        let mut simulator = Simulator::with_map_mode(42, CityMap::London, GameMode::Creative);
        assert_eq!(simulator.advance_ticks(600).executed_ticks, 600);
        black_box(simulator);
    });
}

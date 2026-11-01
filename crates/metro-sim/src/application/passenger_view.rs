//! Shared visible queue layout for the renderer and semantic agent sensor.
//! Small queues retain FIFO glyphs; larger queues expose a FIFO prefix followed
//! by destination counts. The hidden order within those counts is never sensed.
use crate::game::{passengers::StationQueue, stations::Shape};
use bevy::prelude::*;

pub const QUEUE_GLYPH_LIMIT: usize = 24;

pub fn queue_glyph_position(index: usize, interchange: bool) -> Vec2 {
    Vec2::new(
        (if interchange { 32. } else { 24. }) + (index % 6) as f32 * 16.,
        8. - (index / 6) as f32 * 16.,
    )
}

#[derive(Debug, Clone, Copy)]
pub struct QueueCount {
    pub destination: Shape,
    pub count: usize,
    pub position: Vec2,
}

pub fn queue_overflow(queue: &StationQueue, interchange: bool) -> Vec<QueueCount> {
    let mut counts = [0_usize; 10];
    for passenger in queue.passengers.iter().skip(QUEUE_GLYPH_LIMIT) {
        let index = Shape::ALL
            .iter()
            .position(|shape| *shape == passenger.destination)
            .unwrap();
        counts[index] += 1;
    }
    Shape::ALL
        .into_iter()
        .zip(counts)
        .filter(|(_, count)| *count > 0)
        .enumerate()
        .map(|(index, (destination, count))| QueueCount {
            destination,
            count,
            position: Vec2::new(
                (if interchange { 32. } else { 24. }) + (index % 2) as f32 * 96.,
                -64. - (index / 2) as f32 * 18.,
            ),
        })
        .collect()
}

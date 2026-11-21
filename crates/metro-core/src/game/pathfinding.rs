//! Destination-specific shortest travel costs, rebuilt when the map changes.
use crate::game::{
    motion::travel_time, network::Network, simulation::STATION_DWELL, stations::Shape,
};
use bevy::prelude::*;
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap, HashSet},
};

#[derive(Resource, Default)]
pub struct Routing {
    distances: HashMap<(Entity, Shape), f32>,
}
impl Routing {
    pub fn build(network: &Network, stations: &[(Entity, Shape, Vec2)]) -> Self {
        Self::build_with_interchanges(network, stations, &HashSet::new())
    }
    pub fn build_with_interchanges(
        network: &Network,
        stations: &[(Entity, Shape, Vec2)],
        interchanges: &HashSet<Entity>,
    ) -> Self {
        let positions: HashMap<_, _> = stations.iter().map(|(id, _, p)| (*id, *p)).collect();
        let layout = crate::game::tracks::TrackLayout::new(network, |entity| {
            positions.get(&entity).copied()
        });
        let mut reverse_edges: HashMap<Entity, Vec<(Entity, f32)>> = HashMap::new();
        for (index, line) in network.lines.iter().enumerate() {
            for (from, to) in line.connections() {
                let Some(length) = layout.length_for(index, from, to) else {
                    continue;
                };
                let travel = travel_time(length, 0.);
                let dwell = |station| {
                    if interchanges.contains(&station) {
                        crate::game::interchanges::INTERCHANGE_DWELL
                    } else {
                        STATION_DWELL
                    }
                };
                reverse_edges
                    .entry(to)
                    .or_default()
                    .push((from, travel + dwell(from)));
                // Open routes have service in both directions. Loops keep their direction.
                if !line.closed {
                    reverse_edges
                        .entry(from)
                        .or_default()
                        .push((to, travel + dwell(to)));
                }
            }
        }
        let mut distances = HashMap::new();
        let mut frontier = BinaryHeap::new();
        for shape in Shape::ALL {
            for &(station, destination, _) in stations {
                if destination == shape {
                    distances.insert((station, shape), 0.);
                    frontier.push(Reverse((0_u32, station)));
                }
            }
            // All costs are nonnegative, so their float bits preserve ordering.
            while let Some(Reverse((cost, station))) = frontier.pop() {
                let cost = f32::from_bits(cost);
                if distances
                    .get(&(station, shape))
                    .is_some_and(|previous| *previous < cost)
                {
                    continue;
                }
                for (neighbor, edge) in reverse_edges.get(&station).into_iter().flatten() {
                    let next = cost + edge;
                    let previous = distances.entry((*neighbor, shape)).or_insert(f32::INFINITY);
                    if next < *previous {
                        *previous = next;
                        frontier.push(Reverse((next.to_bits(), *neighbor)));
                    }
                }
            }
        }
        Self { distances }
    }
    pub fn cost(&self, station: Entity, shape: Shape) -> f32 {
        self.distances
            .get(&(station, shape))
            .copied()
            .unwrap_or(f32::INFINITY)
    }
    /// Boarding must make strict progress, preventing circular rides and transfer loops.
    pub fn progresses(&self, from: Entity, to: Entity, shape: Shape) -> bool {
        self.cost(to, shape) + 0.0001 < self.cost(from, shape)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::network::Line;
    fn map() -> (Network, Vec<(Entity, Shape, Vec2)>) {
        let stations = (1..=4)
            .map(|n| {
                (
                    Entity::from_bits(n),
                    if n == 3 { Shape::Square } else { Shape::Circle },
                    Vec2::new(n as f32 * 65.0, 0.0),
                )
            })
            .collect::<Vec<_>>();
        let mut network = Network::default();
        network.lines[0] = Line {
            stops: vec![stations[0].0, stations[1].0],
            closed: false,
        };
        network.lines[1] = Line {
            stops: vec![stations[1].0, stations[2].0],
            closed: false,
        };
        (network, stations)
    }
    #[test]
    fn routes_across_transfers_and_leaves_disconnected_stations_unreachable() {
        let (network, s) = map();
        let routing = Routing::build(&network, &s);
        assert!(
            (routing.cost(s[0].0, Shape::Square)
                - 2.0
                    * ((2.
                        * 65.
                        * (1. / crate::game::motion::ACCELERATION
                            + 1. / crate::game::motion::DECELERATION))
                        .sqrt()
                        + STATION_DWELL))
                .abs()
                < 0.001
        );
        assert!(routing.progresses(s[0].0, s[1].0, Shape::Square));
        assert!(!routing.progresses(s[1].0, s[0].0, Shape::Square));
        assert!(routing.cost(s[3].0, Shape::Square).is_infinite());
        assert!(!routing.progresses(s[3].0, s[0].0, Shape::Triangle));
    }
    #[test]
    fn directed_loops_follow_the_actual_train_direction_and_refresh_after_edits() {
        let (mut network, s) = map();
        network.lines[0] = Line {
            stops: vec![s[0].0, s[1].0, s[2].0],
            closed: true,
        };
        network.lines[1] = default();
        let routing = Routing::build(&network, &s);
        assert!(routing.cost(s[0].0, Shape::Square) > routing.cost(s[1].0, Shape::Square));
        network.lines[0] = default();
        assert!(
            Routing::build(&network, &s)
                .cost(s[0].0, Shape::Square)
                .is_infinite()
        );
    }
}

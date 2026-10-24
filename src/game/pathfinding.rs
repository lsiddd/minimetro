//! Destination-specific shortest travel costs, rebuilt when the map changes.
use crate::game::{
    motion::travel_time, network::Network, simulation::STATION_DWELL, stations::Shape,
};
use bevy::prelude::*;
use std::collections::{HashMap, HashSet};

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
        let mut reverse_edges: HashMap<Entity, Vec<(Entity, f32)>> = HashMap::new();
        for (index, line) in network.lines.iter().enumerate() {
            let mut stops = line.stops.clone();
            if line.closed
                && let Some(first) = stops.first().copied()
            {
                stops.push(first);
            }
            for pair in stops.windows(2) {
                let Some(path) =
                    crate::game::tracks::path_for(network, index, pair[0], pair[1], |entity| {
                        positions.get(&entity).copied()
                    })
                else {
                    continue;
                };
                let travel = travel_time(path.length, 0.);
                let dwell = |station| {
                    if interchanges.contains(&station) {
                        crate::game::interchanges::INTERCHANGE_DWELL
                    } else {
                        STATION_DWELL
                    }
                };
                reverse_edges
                    .entry(pair[1])
                    .or_default()
                    .push((pair[0], travel + dwell(pair[0])));
                // Open routes have service in both directions. Loops keep their direction.
                if !line.closed {
                    reverse_edges
                        .entry(pair[0])
                        .or_default()
                        .push((pair[1], travel + dwell(pair[1])));
                }
            }
        }
        let mut distances = HashMap::new();
        for shape in Shape::ALL {
            let mut frontier: Vec<(Entity, f32)> = stations
                .iter()
                .filter(|(_, s, _)| *s == shape)
                .map(|(e, _, _)| (*e, 0.0))
                .collect();
            while !frontier.is_empty() {
                let index = frontier
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| a.1.total_cmp(&b.1))
                    .unwrap()
                    .0;
                let (station, cost) = frontier.swap_remove(index);
                if distances
                    .get(&(station, shape))
                    .is_some_and(|previous| *previous <= cost)
                {
                    continue;
                }
                distances.insert((station, shape), cost);
                for (neighbor, edge) in reverse_edges.get(&station).into_iter().flatten() {
                    frontier.push((*neighbor, cost + edge));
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
        assert!((routing.cost(s[0].0, Shape::Square) - 2.0 * (1.75 + STATION_DWELL)).abs() < 0.001);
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

//! Ordered routes and transactional editing. A drag commits only on release.
use crate::game::modes::GameMode;
use bevy::prelude::*;
use std::collections::HashSet;

pub const MAX_LINES: usize = 7;

#[derive(Debug, Default, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Line {
    #[serde(with = "crate::game::serialization::entities")]
    pub stops: Vec<Entity>,
    pub closed: bool,
}

impl Line {
    /// Consecutive connections, including a loop's closing edge, without a copy
    /// of the stop list. Direction and ordering match the route definition.
    pub fn connections(&self) -> impl Iterator<Item = (Entity, Entity)> + '_ {
        let closing = self
            .closed
            .then(|| self.stops.last().copied().zip(self.stops.first().copied()))
            .flatten();
        self.stops
            .windows(2)
            .map(|pair| (pair[0], pair[1]))
            .chain(closing)
    }
}

#[derive(Resource, Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Network {
    pub lines: [Line; 7],
    pub unlocked: usize,
    pub selected: usize,
    /// Reusing a retired colour creates a different line even at the same stations.
    pub generations: [u64; MAX_LINES],
    pub(crate) revision: u64,
    // First revision of each current link, in Line::connections order.
    pub(crate) link_revisions: [Vec<u64>; MAX_LINES],
    #[serde(skip)]
    pub(crate) track_cache: std::sync::Arc<std::sync::Mutex<crate::game::corridors::LayoutMemo>>,
}

impl Default for Network {
    fn default() -> Self {
        Self {
            lines: default(),
            unlocked: 3,
            selected: 0,
            generations: [0; MAX_LINES],
            revision: 0,
            link_revisions: default(),
            track_cache: default(),
        }
    }
}

impl Network {
    /// Reserve separate ages for trains from a closed route, trains on a discarded
    /// link of the current route, and trains on subsequently imported live links.
    pub fn for_reconstruction(unlocked: usize) -> Self {
        Self {
            unlocked,
            revision: 1,
            generations: [1; MAX_LINES],
            ..default()
        }
    }

    pub(crate) fn validate_line_edit(
        &self,
        index: usize,
        line: &Line,
        mode: GameMode,
    ) -> Result<(), String> {
        if index >= self.unlocked
            || index >= self.lines.len()
            || line.stops.len() == 1
            || (line.closed && line.stops.len() < 3)
            || line.stops.iter().collect::<HashSet<_>>().len() != line.stops.len()
        {
            return Err("Invalid line or repeated stations".into());
        }
        for (a, b) in line.connections() {
            let shared = self
                .lines
                .iter()
                .enumerate()
                .filter(|(i, other)| *i != index && crate::game::tracks::connects(other, a, b))
                .count();
            if shared >= 4 {
                return Err("At most four lines may share the same connection".into());
            }
        }
        if !mode.allows_line_change(&self.lines[index], line) {
            return Err("Game mode forbids this route change".into());
        }
        Ok(())
    }

    pub fn replace_line(&mut self, index: usize, line: Line, mode: GameMode) -> bool {
        if self.validate_line_edit(index, &line, mode).is_err() {
            return false;
        }
        self.install_line(index, line);
        true
    }

    /// A disjoint replacement in the public command represents closing the
    /// old line and drawing a new one. Partial edits preserve its trains.
    pub(crate) fn install_line(&mut self, index: usize, line: Line) {
        let old = &self.lines[index];
        if *old == line {
            return;
        }
        self.revision += 1;
        let revisions = line
            .connections()
            .map(|(a, b)| self.link_revision(index, a, b).unwrap_or(self.revision))
            .collect();
        if !old.stops.is_empty() && !old.stops.iter().any(|stop| line.stops.contains(stop)) {
            self.generations[index] = self.revision;
        }
        self.link_revisions[index] = revisions;
        self.lines[index] = line;
    }

    pub fn link_revision(&self, index: usize, a: Entity, b: Entity) -> Option<u64> {
        // Imported initial layouts have revision zero until their first edit.
        self.lines
            .get(index)?
            .connections()
            .position(|pair| pair == (a, b) || pair == (b, a))
            .map(|i| self.link_revisions[index].get(i).copied().unwrap_or(0))
    }

    pub(crate) fn retains_link(&self, index: usize, a: Entity, b: Entity, since: u64) -> bool {
        self.link_revision(index, a, b)
            .is_some_and(|created| created <= since && self.generations[index] <= since)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Draft {
    pub line: usize,
    pub route: Line,
    prepend: bool,
    insertion: Option<Insertion>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
struct Insertion {
    after: usize,
    tail: Entity,
    added: usize,
}

impl Draft {
    pub fn begin(line: usize, route: &Line, station: Entity) -> Option<Self> {
        if route.closed {
            return None;
        }
        let prepend = route.stops.first() == Some(&station);
        if !route.stops.is_empty() && !prepend && route.stops.last() != Some(&station) {
            return None;
        }
        let mut route = route.clone();
        if route.stops.is_empty() {
            route.stops.push(station);
        }
        Some(Self {
            line,
            route,
            prepend,
            insertion: None,
        })
    }

    pub fn begin_insert(
        line: usize,
        route: &Line,
        edge: usize,
        mode: crate::game::modes::GameMode,
    ) -> Option<Self> {
        let edges = if route.closed {
            route.stops.len()
        } else {
            route.stops.len().saturating_sub(1)
        };
        if mode == crate::game::modes::GameMode::Extreme || route.stops.len() < 2 || edge >= edges {
            return None;
        }
        Some(Self {
            line,
            route: route.clone(),
            prepend: false,
            insertion: Some(Insertion {
                after: edge,
                tail: route.stops[(edge + 1) % route.stops.len()],
                added: 0,
            }),
        })
    }

    /// The active gap between inserted stops and the unchanged tail.
    pub fn insertion_gap(&self) -> Option<(Entity, Entity)> {
        self.insertion
            .as_ref()
            .map(|insert| (self.route.stops[insert.after + insert.added], insert.tail))
    }

    pub fn endpoint(&self) -> Entity {
        if let Some(insert) = &self.insertion {
            self.route.stops[insert.after + insert.added]
        } else if self.prepend {
            self.route.stops[0]
        } else {
            *self
                .route
                .stops
                .last()
                .expect("A draft always has an endpoint")
        }
    }

    pub fn visit(&mut self, station: Entity) {
        if let Some(insert) = &mut self.insertion {
            let cursor = insert.after + insert.added;
            if station == self.route.stops[cursor] {
                return;
            }
            if insert.added > 0 && self.route.stops[cursor - 1] == station {
                self.route.stops.remove(cursor);
                insert.added -= 1;
            } else if !self.route.stops.contains(&station) {
                self.route.stops.insert(cursor + 1, station);
                insert.added += 1;
            }
            return;
        }
        if self.route.closed || station == self.endpoint() {
            return;
        }
        let n = self.route.stops.len();
        let previous = if self.prepend {
            self.route.stops.get(1)
        } else {
            n.checked_sub(2).and_then(|i| self.route.stops.get(i))
        };
        if previous == Some(&station) {
            if self.prepend {
                self.route.stops.remove(0);
            } else {
                self.route.stops.pop();
            }
        } else if self.route.stops.contains(&station) {
            let opposite = if self.prepend {
                self.route.stops.last()
            } else {
                self.route.stops.first()
            };
            if n >= 3 && opposite == Some(&station) {
                self.route.closed = true;
            }
        } else if self.prepend {
            self.route.stops.insert(0, station);
        } else {
            self.route.stops.push(station);
        }
    }

    pub fn visit_in_mode(
        &mut self,
        station: Entity,
        network: &Network,
        mode: crate::game::modes::GameMode,
    ) {
        let mut proposed = self.clone();
        proposed.visit(station);
        if mode.allows_line_change(&network.lines[self.line], &proposed.route) {
            *self = proposed;
        }
    }

    pub fn commit(self, network: &mut Network, mode: crate::game::modes::GameMode) {
        if self.route.stops.len() >= 2 {
            network.replace_line(self.line, self.route, mode);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ids() -> [Entity; 4] {
        [
            Entity::from_bits(1),
            Entity::from_bits(2),
            Entity::from_bits(3),
            Entity::from_bits(4),
        ]
    }
    #[test]
    fn extends_both_ends_without_changing_existing_route_before_commit() {
        let [a, b, c, d] = ids();
        let mut network = Network::default();
        network.lines[0].stops = vec![b, c];
        let mut draft = Draft::begin(0, &network.lines[0], b).unwrap();
        draft.visit(a);
        assert_eq!(network.lines[0].stops, vec![b, c]);
        draft.commit(&mut network, crate::game::modes::GameMode::Normal);
        let mut draft = Draft::begin(0, &network.lines[0], c).unwrap();
        draft.visit(d);
        draft.commit(&mut network, crate::game::modes::GameMode::Normal);
        assert_eq!(network.lines[0].stops, vec![a, b, c, d]);
        assert!(Draft::begin(0, &network.lines[0], b).is_none());
    }
    #[test]
    fn backtracking_removes_last_stop_and_only_valid_loops_close() {
        let [a, b, c, _] = ids();
        let mut draft = Draft::begin(0, &Line::default(), a).unwrap();
        draft.visit(b);
        draft.visit(c);
        draft.visit(b);
        assert_eq!(draft.route.stops, vec![a, b]);
        draft.visit(c);
        draft.visit(a);
        assert!(draft.route.closed);
        assert_eq!(draft.route.stops, vec![a, b, c]);
    }
    #[test]
    fn single_station_does_not_replace_network() {
        let [a, _, _, _] = ids();
        let mut network = Network::default();
        Draft::begin(0, &Line::default(), a)
            .unwrap()
            .commit(&mut network, crate::game::modes::GameMode::Normal);
        assert!(network.lines[0].stops.is_empty());
        assert_eq!(network.unlocked, 3);
        assert_eq!(network.lines.len(), 7);
    }
    #[test]
    fn extreme_preserves_committed_stops_but_allows_undoing_uncommitted_extensions() {
        use crate::game::modes::GameMode;
        let [a, b, c, d] = ids();
        let mut network = Network::default();
        network.lines[0].stops = vec![a, b];
        let original = network.lines[0].clone();
        let mut draft = Draft::begin(0, &original, b).unwrap();
        draft.visit_in_mode(a, &network, GameMode::Extreme);
        assert_eq!(draft.route, original);
        draft.visit_in_mode(c, &network, GameMode::Extreme);
        draft.visit_in_mode(d, &network, GameMode::Extreme);
        draft.visit_in_mode(c, &network, GameMode::Extreme);
        assert_eq!(draft.route.stops, vec![a, b, c]);
        draft.commit(&mut network, GameMode::Extreme);
        assert_eq!(network.lines[0].stops, vec![a, b, c]);
        assert!(!network.replace_line(0, original, GameMode::Extreme));
        assert!(!network.replace_line(0, Line::default(), GameMode::Extreme));
        assert!(!network.replace_line(
            0,
            Line {
                stops: vec![a, d, b, c],
                closed: false
            },
            GameMode::Extreme
        ));
    }
    #[test]
    fn extreme_can_prepend_or_close_a_route_and_closed_circuits_are_permanent() {
        use crate::game::modes::GameMode;
        let [a, b, c, d] = ids();
        let mut network = Network::default();
        network.lines[0].stops = vec![b, c];
        let mut draft = Draft::begin(0, &network.lines[0], b).unwrap();
        draft.visit_in_mode(a, &network, GameMode::Extreme);
        draft.commit(&mut network, GameMode::Extreme);
        assert_eq!(network.lines[0].stops, vec![a, b, c]);
        let mut draft = Draft::begin(0, &network.lines[0], c).unwrap();
        draft.visit_in_mode(a, &network, GameMode::Extreme);
        draft.commit(&mut network, GameMode::Extreme);
        let circuit = network.lines[0].clone();
        assert!(circuit.closed);
        assert!(Draft::begin(0, &circuit, c).is_none());
        assert!(!network.replace_line(
            0,
            Line {
                stops: vec![a, b, c, d],
                closed: true
            },
            GameMode::Extreme
        ));
        assert!(!network.replace_line(
            0,
            Line {
                stops: circuit.stops.clone(),
                closed: false
            },
            GameMode::Extreme
        ));
        assert_eq!(network.lines[0], circuit);
        assert!(network.replace_line(0, Line::default(), GameMode::Normal));
    }
    #[test]
    fn insertion_preserves_the_tail_and_undoes_only_new_stops() {
        use crate::game::modes::GameMode;
        let [a, b, c, d] = ids();
        let mut network = Network::default();
        network.lines[0].stops = vec![a, d];
        let original = network.lines[0].clone();
        let mut draft = Draft::begin_insert(0, &original, 0, GameMode::Normal).unwrap();
        draft.visit(b);
        draft.visit(c);
        assert_eq!(draft.route.stops, vec![a, b, c, d]);
        assert_eq!(draft.insertion_gap(), Some((c, d)));
        assert_eq!(network.lines[0], original);
        draft.visit(b);
        draft.visit(a);
        assert_eq!(draft.route, original);
        draft.visit(d);
        assert_eq!(draft.route, original);
        draft.visit(b);
        draft.commit(&mut network, GameMode::Normal);
        assert_eq!(network.lines[0].stops, vec![a, b, d]);
    }
    #[test]
    fn insertion_handles_the_closing_edge_without_rotating_or_opening_a_loop() {
        use crate::game::modes::GameMode;
        let [a, b, c, d] = ids();
        let mut network = Network::default();
        network.lines[0] = Line {
            stops: vec![a, b, c],
            closed: true,
        };
        let mut draft = Draft::begin_insert(0, &network.lines[0], 2, GameMode::Normal).unwrap();
        draft.visit(d);
        assert_eq!(draft.insertion_gap(), Some((d, a)));
        draft.commit(&mut network, GameMode::Normal);
        assert_eq!(
            network.lines[0],
            Line {
                stops: vec![a, b, c, d],
                closed: true
            }
        );
        assert!(Draft::begin_insert(0, &network.lines[0], 4, GameMode::Normal).is_none());
    }
    #[test]
    fn extreme_blocks_insertion_at_pickup_and_commit() {
        use crate::game::modes::GameMode;
        let [a, b, c, _] = ids();
        let mut network = Network::default();
        network.lines[0].stops = vec![a, c];
        assert!(Draft::begin_insert(0, &network.lines[0], 0, GameMode::Extreme).is_none());
        let mut draft = Draft::begin_insert(0, &network.lines[0], 0, GameMode::Normal).unwrap();
        draft.visit(b);
        draft.commit(&mut network, GameMode::Extreme);
        assert_eq!(network.lines[0].stops, vec![a, c]);
    }
}

//! Optional soft features for the final routes touched by a public plan.
use super::{Candidate, Observation, Station};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

type Route<'a> = (&'a [u64], bool);

struct RouteFacts {
    crossings: usize,
    stops: Vec<u64>,
    passengers: Vec<(u64, usize)>,
}

fn crossing((a, b): (&Station, &Station), (c, d): (&Station, &Station)) -> bool {
    if a.id == c.id || a.id == d.id || b.id == c.id || b.id == d.id {
        return false;
    }
    let u = (b.x - a.x, b.y - a.y);
    let v = (d.x - c.x, d.y - c.y);
    let delta = (c.x - a.x, c.y - a.y);
    let cross = |p: (f64, f64), q: (f64, f64)| p.0 * q.1 - p.1 * q.0;
    let denominator = cross(u, v);
    if denominator.abs() < 0.00001 {
        return false;
    }
    (0.0..=1.0).contains(&(cross(delta, v) / denominator))
        && (0.0..=1.0).contains(&(cross(delta, u) / denominator))
}

fn route_facts((stops, closed): Route, stations: &BTreeMap<u64, &Station>) -> RouteFacts {
    // Form edges before resolving their endpoints so an offscreen gap stays a gap.
    let closing = closed && stops.len() > 2;
    let edges: Vec<_> = stops
        .windows(2)
        .map(|p| (p[0], p[1]))
        .chain(closing.then(|| (stops[stops.len() - 1], stops[0])))
        .filter_map(|(a, b)| Some((*stations.get(&a)?, *stations.get(&b)?)))
        .collect();
    let crossings = edges
        .iter()
        .enumerate()
        .map(|(i, &left)| {
            edges[i + 1..]
                .iter()
                .filter(|&&right| crossing(left, right))
                .count()
        })
        .sum();
    let visible: BTreeSet<_> = stops
        .iter()
        .filter_map(|id| stations.get(id).map(|s| s.id))
        .collect();
    let mut shapes = HashMap::new();
    for id in &visible {
        *shapes.entry(stations[id].shape.as_str()).or_insert(0usize) += 1;
    }
    let mut passengers = Vec::new();
    for id in &visible {
        let s = stations[id];
        for (index, shape) in s.queue.iter().enumerate() {
            let count = shapes.get(shape.as_str()).copied().unwrap_or(0);
            if count > usize::from(s.shape == *shape) {
                passengers.push((*id, index));
            }
        }
    }
    RouteFacts {
        crossings,
        stops: visible.into_iter().collect(),
        passengers,
    }
}

pub(super) fn prepare(
    obs: &Observation,
    plans: &[Candidate],
    stations: &BTreeMap<u64, &Station>,
) -> Vec<f32> {
    let lines: BTreeMap<_, Route> = obs
        .lines
        .iter()
        .map(|l| (l.index, (l.stops.as_slice(), l.closed)))
        .collect();
    let trains: BTreeMap<_, _> = obs.trains.iter().map(|t| (t.id, t.line)).collect();
    let mut route_cache = HashMap::new();
    let mut values = Vec::with_capacity(plans.len() * 4);
    for plan in plans {
        let mut final_lines = lines.clone();
        let mut train_moves = BTreeMap::new();
        let mut affected = BTreeSet::new();
        for action in &plan.actions {
            affected.extend(action.line);
            for id in [action.train, action.target].into_iter().flatten() {
                affected.extend(train_moves.get(&id).or_else(|| trains.get(&id)).copied());
            }
            match action.kind.as_str() {
                "set_line" => {
                    if let Some(line) = action.line {
                        final_lines.insert(line, (action.stops(), action.closed.unwrap_or(false)));
                    }
                }
                "move_train" => {
                    if let (Some(id), Some(line)) = (action.train, action.line) {
                        train_moves.insert(id, line);
                    }
                }
                "install_interchange" => {
                    if let Some(id) = action.station.filter(|n| stations.contains_key(n)) {
                        affected.extend(
                            final_lines
                                .iter()
                                .filter(|(_, (stops, _))| stops.contains(&id))
                                .map(|(&line, _)| line),
                        );
                    }
                }
                _ => {}
            }
        }
        let mut crossings = 0;
        let mut passengers = HashSet::new();
        let mut transfers = HashSet::new();
        for line in affected {
            let Some(&route) = final_lines.get(&line) else {
                continue;
            };
            // Durations and fleet actions often share the same route in a catalog.
            let facts = route_cache
                .entry(route)
                .or_insert_with(|| route_facts(route, stations));
            crossings += facts.crossings;
            passengers.extend(facts.passengers.iter().copied());
            for id in &facts.stops {
                if final_lines
                    .iter()
                    .any(|(&other, (stops, _))| other != line && stops.contains(id))
                {
                    transfers.insert(*id);
                }
            }
        }
        let excess = plan
            .public_cost
            .get("estimated_additional_tunnels")
            .and_then(|n| n.as_f64())
            .map_or(0., |extra| {
                let free = plan
                    .public_cost
                    .get("tunnel_budget")
                    .and_then(|n| n.as_f64())
                    .unwrap_or(obs.stock.tunnels as f64);
                (extra - free).max(0.)
            });
        values.extend([
            crossings as f32,
            passengers.len() as f32,
            transfers.len() as f32,
            excess as f32,
        ]);
    }
    values
}

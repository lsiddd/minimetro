use super::{Action, Candidate, Line, Observation, random::Random};
use serde_json::Value;
use std::collections::{BTreeMap, HashSet, VecDeque};

fn forced_actions(obs: &Observation) -> Option<Vec<Action>> {
    if obs.terminal {
        return Some(vec![Action::new("wait")]);
    }
    (!obs.upgrade_offers.is_empty()).then(|| {
        (0..obs.upgrade_offers.len())
            .map(|index| Action {
                index: Some(index),
                ..Action::new("choose_upgrade")
            })
            .collect()
    })
}

pub(super) fn atomic(obs: &Observation, limit: usize, mut rng: Random) -> Vec<Action> {
    if let Some(actions) = forced_actions(obs) {
        return actions;
    }
    let mut stations = obs.stations.iter().collect::<Vec<_>>();
    stations.sort_by_key(|s| s.id);
    let mut ids = stations.iter().map(|s| s.id).collect::<Vec<_>>();
    if ids.len() > 64 {
        ids = rng.sample(&ids, 64);
    }
    let mut lines = obs
        .lines
        .iter()
        .filter(|l| l.index < obs.stock.unlocked_lines)
        .cloned()
        .collect::<Vec<_>>();
    lines.sort_by_key(|l| l.index);
    if lines.is_empty() {
        lines = (0..obs.stock.unlocked_lines)
            .map(|index| Line {
                index,
                ..Line::default()
            })
            .collect();
    }
    let mut groups: Vec<(String, Vec<Action>, usize)> = Vec::new();
    fn add(
        groups: &mut Vec<(String, Vec<Action>, usize)>,
        rng: &mut Random,
        limit: usize,
        action: Action,
    ) {
        let position = groups
            .iter()
            .position(|g| g.0 == action.kind)
            .unwrap_or_else(|| {
                groups.push((action.kind.clone(), Vec::new(), 0));
                groups.len() - 1
            });
        let (_, values, seen) = &mut groups[position];
        *seen += 1;
        if values.len() < limit {
            values.push(action);
        } else {
            let i = rng.below(*seen);
            if i < limit {
                values[i] = action;
            }
        }
    }
    for line in &lines {
        let stops = &line.stops;
        if stops.len() < 2 {
            for (i, first) in ids.iter().enumerate() {
                for second in &ids[i + 1..] {
                    add(
                        &mut groups,
                        &mut rng,
                        limit,
                        Action::route(line.index, vec![*first, *second], false),
                    );
                }
            }
        } else {
            for station in &ids {
                if stops.contains(station) {
                    continue;
                }
                let mut offsets = (0..=stops.len()).collect::<Vec<_>>();
                if offsets.len() > 16 {
                    offsets = rng.sample(&offsets, 16);
                }
                for offset in offsets {
                    let mut route = stops.clone();
                    route.insert(offset, *station);
                    add(
                        &mut groups,
                        &mut rng,
                        limit,
                        Action::route(line.index, route, line.closed),
                    );
                }
            }
            if stops.len() > 2 {
                let mut offsets = (0..stops.len()).collect::<Vec<_>>();
                if offsets.len() > 16 {
                    offsets = rng.sample(&offsets, 16);
                }
                for offset in offsets {
                    let mut route = stops.clone();
                    route.remove(offset);
                    add(
                        &mut groups,
                        &mut rng,
                        limit,
                        Action::route(line.index, route, line.closed),
                    );
                }
                add(
                    &mut groups,
                    &mut rng,
                    limit,
                    Action::route(line.index, stops.clone(), !line.closed),
                );
            }
            add(
                &mut groups,
                &mut rng,
                limit,
                Action::route(
                    line.index,
                    stops.iter().rev().copied().collect(),
                    line.closed,
                ),
            );
            if obs.stock.locomotives > 0 {
                add(
                    &mut groups,
                    &mut rng,
                    limit,
                    Action::line("deploy_train", line.index),
                );
            }
            if obs.trains.iter().any(|t| t.line == line.index) {
                add(
                    &mut groups,
                    &mut rng,
                    limit,
                    Action::line("recall_train", line.index),
                );
                if obs.stock.carriages > 0 {
                    add(
                        &mut groups,
                        &mut rng,
                        limit,
                        Action::line("attach_carriage", line.index),
                    );
                }
            }
            for train in &obs.trains {
                if train.line != line.index {
                    add(
                        &mut groups,
                        &mut rng,
                        limit,
                        Action {
                            train: Some(train.id),
                            ..Action::line("move_train", line.index)
                        },
                    );
                }
            }
        }
    }
    if obs.stock.interchanges > 0 {
        for station in stations {
            if !station.interchange {
                add(
                    &mut groups,
                    &mut rng,
                    limit,
                    Action {
                        station: Some(station.id),
                        ..Action::new("install_interchange")
                    },
                );
            }
        }
    }
    for train in &obs.trains {
        for index in 1..=train.carriages {
            for target in &obs.trains {
                if target.id != train.id {
                    add(
                        &mut groups,
                        &mut rng,
                        limit,
                        Action {
                            train: Some(train.id),
                            index: Some(index),
                            target: Some(target.id),
                            ..Action::new("move_carriage")
                        },
                    );
                }
            }
        }
    }
    for (_, values, _) in &mut groups {
        rng.shuffle(values);
    }
    let mut result = vec![Action::new("wait")];
    while !groups.is_empty() && result.len() < limit {
        let mut index = 0;
        while index < groups.len() && result.len() < limit {
            result.push(groups[index].1.pop().unwrap());
            if groups[index].1.is_empty() {
                groups.remove(index);
            } else {
                index += 1;
            }
        }
    }
    result
}

type GroupKey = (String, (&'static str, u64));
struct Proposals<'a> {
    obs: &'a Observation,
    seen: HashSet<String>,
    groups: Vec<(GroupKey, Vec<(String, Candidate)>)>,
}
impl<'a> Proposals<'a> {
    fn new(obs: &'a Observation) -> Self {
        Self {
            obs,
            seen: HashSet::new(),
            groups: Vec::new(),
        }
    }
    fn add(&mut self, actions: Vec<Action>, family: &str, duration: usize) {
        for action in &actions {
            if action.kind == "set_line" {
                let stops = action.stops();
                if stops.len() == 1
                    || (action.closed.unwrap_or(false) && stops.len() < 3)
                    || action
                        .line
                        .is_none_or(|n| n >= self.obs.stock.unlocked_lines)
                    || stops.iter().collect::<HashSet<_>>().len() != stops.len()
                {
                    return;
                }
            }
        }
        let candidate = Candidate::new(actions, family, duration);
        let key = candidate.key();
        if !self.seen.insert(key.clone()) {
            return;
        }
        let (kind, id) = candidate.actions[0].object();
        let group = (family.to_owned(), (kind, id));
        let index = self
            .groups
            .iter()
            .position(|g| g.0 == group)
            .unwrap_or_else(|| {
                self.groups.push((group, Vec::new()));
                self.groups.len() - 1
            });
        self.groups[index].1.push((key, candidate));
    }
}

pub fn generate(
    obs: &Observation,
    limit: usize,
    mut rng: Random,
) -> Result<Vec<Candidate>, String> {
    if !(3..=65536).contains(&limit) {
        return Err("plan catalog needs 3..65536 slots".into());
    }
    if let Some(actions) = forced_actions(obs) {
        return Ok(actions
            .into_iter()
            .map(|action| {
                let family = action.kind.clone();
                Candidate::new(vec![action], &family, 1)
            })
            .collect());
    }
    let mut proposals = Proposals::new(obs);
    for duration in [1, 2, 4] {
        proposals.add(vec![Action::new("wait")], "wait", duration);
    }
    let lines = obs
        .lines
        .iter()
        .map(|l| (l.index, l))
        .collect::<BTreeMap<_, _>>();
    for mut action in atomic(obs, (limit * 2).max(256), rng.clone()) {
        let mut kind = action.kind.clone();
        if kind == "wait" {
            continue;
        }
        if kind == "set_line" {
            let previous = lines.get(&action.line.unwrap());
            let before = previous.map_or(0, |l| l.stops.len());
            let after = action.stops().len();
            if after < 3 {
                action.closed = Some(false);
            }
            kind = if after > before {
                "extend"
            } else if after < before {
                "remove"
            } else if action.closed.unwrap_or(false) != previous.is_some_and(|l| l.closed) {
                "close"
            } else {
                "reorder"
            }
            .into();
        }
        proposals.add(vec![action], &kind, 1);
    }
    let mut stations = obs.stations.iter().map(|s| s.id).collect::<Vec<_>>();
    stations.sort_unstable();
    for (&index, line) in &lines {
        let stops = &line.stops;
        if stops.len() < 2 {
            continue;
        }
        let edit = |route: Vec<u64>| {
            let closed = line.closed && route.len() >= 3;
            Action::route(index, route, closed)
        };
        proposals.add(vec![Action::route(index, vec![], false)], "clear", 1);
        let mut offsets = (0..stops.len()).collect::<Vec<_>>();
        if offsets.len() > 16 {
            offsets = rng.sample(&offsets, 16);
            offsets.sort_unstable();
        }
        let mut replacements = stations
            .iter()
            .filter(|s| !stops.contains(s))
            .copied()
            .collect::<Vec<_>>();
        if replacements.len() > 32 {
            replacements = rng.sample(&replacements, 32);
            replacements.sort_unstable();
        }
        for &offset in &offsets {
            for &station in &replacements {
                let mut route = stops.clone();
                route[offset] = station;
                proposals.add(vec![edit(route)], "replace", 1);
            }
            for &other in &offsets {
                if other <= offset {
                    continue;
                }
                let mut route = stops.clone();
                route.swap(offset, other);
                proposals.add(vec![edit(route)], "reorder", 1);
                if other > offset + 1 {
                    let mut route = stops.clone();
                    route[offset..=other].reverse();
                    proposals.add(vec![edit(route)], "reorder", 1);
                }
            }
        }
        if stops.len() > 2 {
            for (&target_index, target) in &lines {
                if target_index == index || target.stops.len() < 2 {
                    continue;
                }
                for &offset in &offsets {
                    let station = stops[offset];
                    if target.stops.contains(&station) {
                        continue;
                    }
                    let mut positions = vec![0, target.stops.len(), target.stops.len() / 2];
                    positions.sort_unstable();
                    positions.dedup();
                    for position in positions {
                        let mut source = stops.clone();
                        source.remove(offset);
                        let mut route = target.stops.clone();
                        route.insert(position, station);
                        proposals.add(
                            vec![
                                edit(source),
                                Action::route(target_index, route, target.closed),
                            ],
                            "transfer_stop",
                            1,
                        );
                    }
                }
            }
        }
    }
    let routes = proposals
        .groups
        .iter()
        .filter(|((kind, _), _)| kind == "extend" || kind == "replace")
        .flat_map(|(_, v)| v.iter().take(32).map(|(_, c)| c.actions[0].clone()))
        .collect::<Vec<_>>();
    for action in routes {
        let index = action.line.unwrap();
        if obs.stock.locomotives > 0 {
            proposals.add(
                vec![action.clone(), Action::line("deploy_train", index)],
                "route_fleet",
                1,
            );
        }
        for train in obs.trains.iter().take(16) {
            if train.line != index {
                proposals.add(
                    vec![
                        action.clone(),
                        Action {
                            train: Some(train.id),
                            ..Action::line("move_train", index)
                        },
                    ],
                    "route_fleet",
                    1,
                );
            }
        }
    }
    for (_, values) in &mut proposals.groups {
        values.sort_by(|a, b| a.0.cmp(&b.0));
        let stable = 1.max(4.min(values.len() / 2));
        rng.shuffle(&mut values[stable..]);
    }
    let mut groups = proposals
        .groups
        .into_iter()
        .map(|(k, v)| (k, v.into_iter().map(|(_, c)| c).collect::<VecDeque<_>>()))
        .collect::<BTreeMap<_, _>>();
    let mut families: BTreeMap<String, (Vec<GroupKey>, usize)> = BTreeMap::new();
    for key in groups.keys() {
        families
            .entry(key.0.clone())
            .or_default()
            .0
            .push(key.clone());
    }
    let mut result = Vec::new();
    while !families.is_empty() && result.len() < limit {
        let kinds = families.keys().cloned().collect::<Vec<_>>();
        for kind in kinds {
            let (available, cursor) = families.get_mut(&kind).unwrap();
            let offset = *cursor % available.len();
            let group = &available[offset];
            let values = groups.get_mut(group).unwrap();
            result.push(values.pop_front().unwrap());
            if values.is_empty() {
                available.remove(offset);
            } else {
                *cursor += 1;
            }
            if available.is_empty() {
                families.remove(&kind);
            }
            if result.len() == limit {
                break;
            }
        }
    }
    // Structural validation can discard any proposed edit. Even a very small
    // sampled catalog must leave the actor the option to keep its current network.
    if !result.iter().any(|plan| plan.family == "wait") {
        result.pop();
        result.push(Candidate::new(vec![Action::new("wait")], "wait", 1));
    }
    Ok(result)
}

pub fn costs(source: Value, candidates: &mut Vec<Candidate>) -> Result<(), String> {
    use metro_sim::{
        application::agent::{PublicObservation, plan_cost::public_plan_costs},
        game::commands::ActionPlan,
    };
    let obs: PublicObservation = serde_json::from_value(source).map_err(|e| e.to_string())?;
    let plans: Vec<ActionPlan> = candidates
        .iter()
        .map(|c| serde_json::from_value(serde_json::json!({"actions":c.actions})))
        .collect::<Result<_, _>>()
        .map_err(|e| e.to_string())?;
    let wait = candidates
        .iter()
        .position(|c| c.family == "wait")
        .expect("nonterminal play catalogs always contain a wait");
    let costs = plans
        .chunks(256)
        .map(|chunk| public_plan_costs(&obs, chunk))
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    let values: Vec<BTreeMap<String, Value>> = costs
        .into_iter()
        .map(|c| serde_json::from_value(serde_json::to_value(c).unwrap()).unwrap())
        .collect();
    let current = values[wait]["estimated_tunnels"].as_u64().unwrap();
    for (candidate, mut cost) in candidates.iter_mut().zip(values) {
        cost.insert(
            "estimated_additional_tunnels".into(),
            cost["estimated_tunnels"]
                .as_u64()
                .unwrap()
                .saturating_sub(current)
                .into(),
        );
        candidate.public_cost = cost;
    }
    candidates.retain(|c| c.public_cost["structural_valid"] == true);
    Ok(())
}

use super::{Action, Candidate, Observation, Station};
use std::{
    borrow::Cow,
    collections::{BTreeMap, HashSet},
};

const TYPES: [&str; 9] = [
    "wait",
    "set_line",
    "deploy_train",
    "recall_train",
    "attach_carriage",
    "move_train",
    "move_carriage",
    "install_interchange",
    "choose_upgrade",
];

fn descriptor(
    obs: &Observation,
    stations: &BTreeMap<u64, &Station>,
    action: &Action,
    lines: &[super::Line],
    locomotives: usize,
) -> [f32; 36] {
    let mut f = [0.0_f64; 36];
    for (i, kind) in TYPES.iter().enumerate() {
        f[i] = f64::from(action.kind == *kind);
    }
    f[9] = action.line.unwrap_or(0) as f64 / 7.;
    f[10] = f64::from(action.closed.unwrap_or(false));
    let stops = action.stops();
    f[11] = stops.len() as f64 / 32.;
    let route = stops
        .iter()
        .filter_map(|id| stations.get(id).copied())
        .collect::<Vec<_>>();
    if let Some(first) = stops.first().and_then(|id| stations.get(id)) {
        f[12] = first.x / 1000.;
        f[13] = first.y / 1000.;
    }
    if let Some(last) = stops.last().and_then(|id| stations.get(id)) {
        f[14] = last.x / 1000.;
        f[15] = last.y / 1000.;
    }
    f[16] = action
        .segments()
        .filter_map(|(a, b)| {
            let (a, b) = (stations.get(&a)?, stations.get(&b)?);
            Some((a.x - b.x).hypot(a.y - b.y))
        })
        .sum::<f64>()
        / 2000.;
    if let Some(target) = action.station.and_then(|id| stations.get(&id)) {
        f[17] = target.queue.len() as f64 / 24.;
        f[18] = target.pressure;
    }
    if action.kind == "choose_upgrade"
        && let Some(offer) = obs.upgrade_offers.get(action.index.unwrap_or(0))
    {
        for (i, kind) in [
            "line",
            "carriage",
            "tunnels",
            "interchange",
            "locomotives",
            "shinkansen",
        ]
        .iter()
        .enumerate()
        {
            f[12 + i] = f64::from(offer.eq_ignore_ascii_case(kind));
        }
    }
    f[19] = action.index.unwrap_or(0) as f64 / 4.;
    let lines = lines
        .iter()
        .map(|l| (l.index, l))
        .collect::<BTreeMap<_, _>>();
    let previous = action
        .line
        .and_then(|id| lines.get(&id))
        .map_or(&[][..], |l| l.stops.as_slice());
    let covered = lines
        .values()
        .flat_map(|l| l.stops.iter().copied())
        .collect::<HashSet<_>>();
    let other = lines
        .values()
        .filter(|l| Some(l.index) != action.line)
        .flat_map(|l| l.stops.iter().copied())
        .collect::<HashSet<_>>();
    let served = lines
        .values()
        .filter(|l| obs.trains.iter().any(|t| t.line == l.index))
        .flat_map(|l| l.stops.iter().copied())
        .collect::<HashSet<_>>();
    let size = stations.len().max(1) as f64;
    let distinct = stops.iter().copied().collect::<HashSet<_>>();
    f[20] = obs
        .trains
        .iter()
        .filter(|t| Some(t.line) == action.line)
        .count() as f64
        / 8.;
    f[21] = previous.len() as f64 / 32.;
    if action.kind == "set_line" {
        f[22] = (stops.len() as f64 - previous.len() as f64) / 32.;
    }
    f[23] = route.iter().map(|s| &s.shape).collect::<HashSet<_>>().len() as f64 / 10.;
    f[24] = distinct
        .difference(&covered)
        .filter(|n| stations.contains_key(n))
        .count() as f64
        / size;
    if action.kind == "set_line" {
        f[25] = previous
            .iter()
            .copied()
            .collect::<HashSet<_>>()
            .iter()
            .filter(|n| stations.contains_key(n) && !distinct.contains(n) && !other.contains(n))
            .count() as f64
            / size;
    }
    f[26] = route.iter().map(|s| s.queue.len()).sum::<usize>() as f64 / 96.;
    f[27] = route
        .iter()
        .map(|s| s.pressure)
        .reduce(f64::max)
        .unwrap_or(0.);
    f[28] = covered.iter().filter(|n| stations.contains_key(n)).count() as f64 / size;
    f[29] = served.iter().filter(|n| stations.contains_key(n)).count() as f64 / size;
    f[30] = stations.values().map(|s| s.queue.len()).sum::<usize>() as f64 / 96.;
    f[31] = stations
        .values()
        .map(|s| s.pressure)
        .reduce(f64::max)
        .unwrap_or(0.);
    f[32] = obs.trains.len() as f64 / 8.;
    f[33] = locomotives as f64 / 8.;
    f[34] = stations.len() as f64 / 32.;
    f[35] = obs.elapsed_seconds / 600.;
    f.map(|v| v as f32)
}

pub fn prepare(
    obs: &Observation,
    plans: &[Candidate],
    identity: &BTreeMap<(String, u64), i64>,
    route_context: bool,
) -> Result<BTreeMap<&'static str, Vec<u8>>, String> {
    let global = *identity
        .get(&("global".into(), 0))
        .ok_or("missing global identity")?;
    let stations = obs
        .stations
        .iter()
        .map(|s| (s.id, s))
        .collect::<BTreeMap<_, _>>();
    let mut ints: BTreeMap<&str, Vec<i64>> = [
        "command_sources",
        "source_commands",
        "command_plan",
        "command_position",
        "segment_starts",
        "segment_ends",
        "segment_commands",
        "objects",
    ]
    .into_iter()
    .map(|k| (k, Vec::new()))
    .collect();
    let mut floats: BTreeMap<&str, Vec<f32>> =
        ["descriptors", "segment_positions", "durations", "costs"]
            .into_iter()
            .map(|k| (k, Vec::new()))
            .collect();
    let mut command_count = 0;
    if route_context {
        floats.insert(
            "route_context",
            super::route_context::prepare(obs, plans, &stations),
        );
    }
    for (plan_index, plan) in plans.iter().enumerate() {
        if plan.actions.is_empty() || plan.actions.len() > 3 {
            return Err("a plan must contain one to three commands".into());
        }
        let (kind, id) = plan.actions[0].object();
        ints.get_mut("objects")
            .unwrap()
            .push(*identity.get(&(kind.into(), id)).unwrap_or(&global));
        floats
            .get_mut("durations")
            .unwrap()
            .extend([1, 2, 4].map(|n| f32::from(plan.duration == n)));
        let cost = &plan.public_cost;
        let tunnels = cost
            .get("estimated_additional_tunnels")
            .or_else(|| cost.get("estimated_tunnels"))
            .and_then(|n| n.as_f64())
            .unwrap_or(0.);
        floats.get_mut("costs").unwrap().extend([
            tunnels as f32 / 8.,
            cost.get("tunnel_budget")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.) as f32
                / 8.,
            f32::from(
                cost.get("complete_geometry")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
            ),
            f32::from(!cost.is_empty()),
        ]);
        let mut lines = Cow::Borrowed(obs.lines.as_slice());
        let mut locomotives = obs.stock.locomotives;
        for (position, action) in plan.actions.iter().enumerate() {
            let mut keys = Vec::new();
            if let Some(n) = action.line {
                keys.push(("line".into(), n as u64));
            }
            if let Some(n) = action.station {
                keys.push(("station".into(), n));
            }
            if let Some(n) = action.train {
                keys.push(("train".into(), n));
            }
            if let Some(n) = action.target {
                keys.push(("train".into(), n));
            }
            keys.extend(action.stops().iter().map(|n| ("station".into(), *n)));
            let mut sources = keys
                .iter()
                .filter_map(|key| identity.get(key).copied())
                .collect::<Vec<_>>();
            if sources.is_empty() {
                sources.push(global);
            }
            ints.get_mut("source_commands")
                .unwrap()
                .extend(std::iter::repeat_n(command_count, sources.len()));
            ints.get_mut("command_sources").unwrap().extend(sources);
            let segment_count = action.segments().count() as f64;
            for (i, (a, b)) in action.segments().enumerate() {
                let (Some(from), Some(to)) = (
                    identity.get(&("station".into(), a)),
                    identity.get(&("station".into(), b)),
                ) else {
                    continue;
                };
                ints.get_mut("segment_starts").unwrap().push(*from);
                ints.get_mut("segment_ends").unwrap().push(*to);
                ints.get_mut("segment_commands")
                    .unwrap()
                    .push(command_count);
                floats.get_mut("segment_positions").unwrap().extend([
                    (i as f64 / segment_count) as f32,
                    ((i + 1) as f64 / segment_count) as f32,
                ]);
            }
            floats.get_mut("descriptors").unwrap().extend(descriptor(
                obs,
                &stations,
                action,
                &lines,
                locomotives,
            ));
            ints.get_mut("command_plan")
                .unwrap()
                .push(plan_index as i64);
            ints.get_mut("command_position")
                .unwrap()
                .push(position as i64);
            if position + 1 < plan.actions.len() {
                if action.kind == "set_line" {
                    let index = action.line.unwrap_or(0);
                    let lines = lines.to_mut();
                    if !lines.iter().any(|l| l.index == index) {
                        lines.push(super::Line {
                            index,
                            ..Default::default()
                        });
                    }
                    let line = lines.iter_mut().find(|l| l.index == index).unwrap();
                    line.stops = action.stops().to_vec();
                    line.closed = action.closed.unwrap_or(false);
                } else if action.kind == "deploy_train" {
                    locomotives = locomotives.saturating_sub(1);
                }
            }
            command_count += 1;
        }
    }
    Ok(ints
        .into_iter()
        .map(|(k, v)| (k, v.into_iter().flat_map(i64::to_ne_bytes).collect()))
        .chain(
            floats
                .into_iter()
                .map(|(k, v)| (k, v.into_iter().flat_map(f32::to_ne_bytes).collect())),
        )
        .collect())
}

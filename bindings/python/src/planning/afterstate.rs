//! Public service-network descriptors after applying each proposed edit on paper.
use super::{Candidate, Observation};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyByteArray};
use std::collections::HashMap;

const GRAPH_WIDTH: usize = 45;
const WIDTH: usize = 68;
const FAMILIES: [&str; 16] = [
    "wait",
    "extend",
    "remove",
    "reorder",
    "replace",
    "close",
    "clear",
    "route_fleet",
    "transfer_stop",
    "move_train",
    "recall_train",
    "deploy_train",
    "attach_carriage",
    "install_interchange",
    "move_carriage",
    "choose_upgrade",
];
const UPGRADES: [&str; 4] = ["Line", "Tunnels", "Carriage", "Interchange"];
const COMMON_SHAPES: [&str; 3] = ["Circle", "Triangle", "Square"];

#[derive(Clone, Default)]
struct Service {
    stops: Vec<usize>,
    closed: bool,
    trains: i32,
    units: i32,
}

struct Network<'a> {
    obs: &'a Observation,
    ids: HashMap<u64, usize>,
    trains: HashMap<u64, (usize, i32)>,
    original: Vec<Service>,
    shapes: Vec<usize>,
    queues: Vec<Vec<f64>>,
    demand: Vec<f64>,
    geometry: Vec<f64>,
}

impl<'a> Network<'a> {
    fn new(obs: &'a Observation) -> Result<Self, String> {
        let n = obs.stations.len();
        if n == 0 {
            return Err("network descriptors require a station".into());
        }
        let ids: HashMap<_, _> = obs
            .stations
            .iter()
            .enumerate()
            .map(|(i, s)| (s.id, i))
            .collect();
        let mut kinds: Vec<_> = obs.stations.iter().map(|s| &s.shape).collect();
        kinds.sort_unstable();
        kinds.dedup();
        let shapes = obs
            .stations
            .iter()
            .map(|s| kinds.binary_search(&&s.shape).unwrap())
            .collect();
        let queues: Vec<Vec<f64>> = obs
            .stations
            .iter()
            .map(|s| {
                let mut q = vec![0.; kinds.len()];
                for shape in &s.queue {
                    if let Ok(i) = kinds.binary_search(&shape) {
                        q[i] += 1.;
                    }
                }
                q
            })
            .collect();
        let demand = queues.iter().map(|q| q.iter().sum()).collect();
        let geometry = obs
            .stations
            .iter()
            .flat_map(|a| {
                obs.stations
                    .iter()
                    .map(move |b| (a.x - b.x).hypot(a.y - b.y) / 100. + 0.25)
            })
            .collect();
        let mut original = vec![Service::default(); obs.lines.len()];
        for line in &obs.lines {
            let route = original.get_mut(line.index).ok_or("invalid line index")?;
            route.stops = line
                .stops
                .iter()
                .filter_map(|id| ids.get(id).copied())
                .collect();
            route.closed = line.closed;
        }
        let mut trains = HashMap::new();
        for train in &obs.trains {
            let route = original.get_mut(train.line).ok_or("invalid train line")?;
            let units = 1 + train.carriages as i32;
            route.trains += 1;
            route.units += units;
            trains.insert(train.id, (train.line, units));
        }
        Ok(Self {
            obs,
            ids,
            trains,
            original,
            shapes,
            queues,
            demand,
            geometry,
        })
    }

    fn project(&self, plan: &Candidate) -> Result<(Vec<Service>, [f64; WIDTH]), String> {
        let mut routes = self.original.clone();
        let mut row = [0.; WIDTH];
        let family = FAMILIES
            .iter()
            .position(|&f| f == plan.family)
            .ok_or("unknown plan family")?;
        row[GRAPH_WIDTH + family] = 1.;
        for action in &plan.actions {
            if let Some(line) = action.line {
                if line >= routes.len() {
                    return Err("invalid candidate line".into());
                }
                match action.kind.as_str() {
                    "set_line" => {
                        routes[line].stops = action
                            .stops()
                            .iter()
                            .filter_map(|id| self.ids.get(id).copied())
                            .collect();
                        routes[line].closed = action.closed.unwrap_or(false);
                    }
                    "deploy_train" => {
                        routes[line].trains += 1;
                        routes[line].units += 1;
                    }
                    "attach_carriage" => routes[line].units += 1,
                    "recall_train" => {
                        routes[line].trains = (routes[line].trains - 1).max(0);
                        routes[line].units = (routes[line].units - 1).max(0);
                    }
                    "move_train" => {
                        if let Some(&(from, units)) =
                            action.train.and_then(|id| self.trains.get(&id))
                        {
                            routes[from].trains -= 1;
                            routes[from].units -= units;
                            routes[line].trains += 1;
                            routes[line].units += units;
                        }
                    }
                    _ => (),
                }
            } else if action.kind == "move_carriage" {
                if let (Some(&(from, _)), Some(&(to, _))) = (
                    action.train.and_then(|id| self.trains.get(&id)),
                    action.target.and_then(|id| self.trains.get(&id)),
                ) {
                    routes[from].units -= 1;
                    routes[to].units += 1;
                }
            } else if action.kind == "choose_upgrade" {
                let offer = action
                    .index
                    .and_then(|i| self.obs.upgrade_offers.get(i))
                    .ok_or("invalid upgrade choice")?;
                if let Some(i) = UPGRADES.iter().position(|&kind| kind == offer) {
                    row[GRAPH_WIDTH + FAMILIES.len() + i] = 1.;
                }
            }
        }
        row[WIDTH - 3] = plan
            .public_cost
            .get("estimated_additional_tunnels")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.);
        row[WIDTH - 2] = f64::from(routes.iter().any(|r| r.trains < 0));
        row[WIDTH - 1] = plan.actions.len().saturating_sub(1) as f64;
        Ok((routes, row))
    }

    fn describe(&self, routes: &[Service]) -> [f64; GRAPH_WIDTH] {
        let n = self.shapes.len();
        let k = self.queues[0].len();
        let mut result = [0.; GRAPH_WIDTH];
        let mut travel = vec![f64::INFINITY; n * n];
        let mut covered = vec![false; n];
        let mut active = vec![0; n];
        let mut frequency = vec![0.; n];
        let mut capacity = vec![0.; n];
        for route in routes {
            result[3] += f64::from(route.trains != 0);
            result[4] += f64::from(route.trains);
            result[5] += f64::from(route.units);
            let stops = &route.stops;
            if stops.len() < 2 {
                continue;
            }
            let mut along = vec![0.; stops.len()];
            for (i, pair) in stops.windows(2).enumerate() {
                along[i + 1] = along[i] + self.geometry[pair[0] * n + pair[1]];
            }
            let last = stops.len() - 1;
            let cycle = along[last]
                + if route.closed {
                    self.geometry[stops[last] * n + stops[0]]
                } else {
                    along[last]
                };
            result[6] += cycle / 10.;
            let headway = cycle / f64::from(route.trains.max(1));
            for (i, &source) in stops.iter().enumerate() {
                covered[source] = true;
                if route.trains == 0 {
                    continue;
                }
                active[source] += 1;
                frequency[source] += 1. / headway.max(0.2);
                capacity[source] += f64::from(route.units) / cycle.max(1.);
                for (j, &target) in stops.iter().enumerate() {
                    let mut ride = (along[i] - along[j]).abs();
                    if route.closed {
                        ride = ride.min(cycle - ride);
                    }
                    let old = &mut travel[source * n + target];
                    *old = old.min(ride + headway / 2.);
                }
            }
        }
        // Every direct ride includes one boarding wait. Chaining them also charges for transfers.
        for via in 0..n {
            for source in 0..n {
                let first = travel[source * n + via];
                if !first.is_finite() {
                    continue;
                }
                for target in 0..n {
                    travel[source * n + target] =
                        travel[source * n + target].min(first + travel[via * n + target]);
                }
            }
        }
        let mut accessibility = vec![0.; n];
        for (i, station) in self.obs.stations.iter().enumerate() {
            let served_here = f64::from(active[i] > 0);
            result[0] += f64::from(covered[i]);
            result[1] += served_here;
            result[2] += f64::from(active[i] > 1);
            let queue = self.demand[i];
            let pressure = station.pressure;
            for (a, w) in [1., queue, pressure, 1. + queue * queue / 10.]
                .into_iter()
                .enumerate()
            {
                result[7 + a * 3] += w * served_here;
                result[8 + a * 3] += w * frequency[i];
                result[9 + a * 3] += w * capacity[i];
            }
            let mut nearest = vec![f64::INFINITY; k];
            for (j, &shape) in self.shapes.iter().enumerate() {
                nearest[shape] = nearest[shape].min(travel[i * n + j]);
            }
            let common = COMMON_SHAPES.iter().position(|&s| s == station.shape);
            for (shape, distance) in nearest.into_iter().enumerate() {
                let reachable = f64::from(distance.is_finite());
                let inverse = 1. / (1. + if distance.is_finite() { distance } else { 1e8 });
                let other = shape != self.shapes[i];
                let waiting = self.queues[i][shape];
                for (a, w) in [
                    f64::from(other),
                    waiting,
                    waiting * (1. + pressure),
                    waiting * (1. + queue / 6.),
                ]
                .into_iter()
                .enumerate()
                {
                    result[19 + a * 3] += w * reachable;
                    result[20 + a * 3] += w * inverse;
                    result[21 + a * 3] += w * inverse.sqrt();
                }
                if other {
                    accessibility[i] += inverse;
                    if let Some(a) = common {
                        result[31 + a * 2] += reachable;
                        result[32 + a * 2] += inverse;
                    }
                }
            }
        }
        for (offset, mut values) in [(37, accessibility), (41, frequency)] {
            values.sort_by(f64::total_cmp);
            for (i, p) in [0., 0.25, 0.5, 1.].into_iter().enumerate() {
                let index = (n - 1) as f64 * p;
                let low = index.floor() as usize;
                let high = index.ceil() as usize;
                result[offset + i] = values[low] + index.fract() * (values[high] - values[low]);
            }
        }
        result
    }
}

/// One row of 68 float64 descriptors per candidate, in the caller's order.
#[pyfunction]
pub fn afterstate_features<'py>(
    py: Python<'py>,
    observation: &Bound<'py, PyAny>,
    candidates: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyByteArray>> {
    let source = crate::objects::extract(observation)?;
    let actions = crate::objects::extract(candidates)?;
    let data = py
        .detach(move || -> Result<Vec<u8>, String> {
            let obs: Observation = serde_json::from_value(source).map_err(|e| e.to_string())?;
            let plans: Vec<Candidate> =
                serde_json::from_value(actions).map_err(|e| e.to_string())?;
            let network = Network::new(&obs)?;
            let before = network.describe(&network.original);
            let mut data = Vec::with_capacity(plans.len() * WIDTH * 8);
            for plan in plans {
                let (routes, mut row) = network.project(&plan)?;
                let after = network.describe(&routes);
                for i in 0..GRAPH_WIDTH {
                    row[i] = after[i] - before[i];
                }
                data.extend(row.into_iter().flat_map(f64::to_le_bytes));
            }
            Ok(data)
        })
        .map_err(PyValueError::new_err)?;
    Ok(PyByteArray::new(py, &data))
}

/// Return the first plan accepted by an independently reconstructed public scenario.
#[pyfunction]
pub fn public_scenario_choice(
    py: Python<'_>,
    observation: &Bound<'_, PyAny>,
    plans: &Bound<'_, PyAny>,
    own_seed: u64,
) -> PyResult<Option<usize>> {
    use metro_sim::application::agent::ScenarioFactory;
    let source = crate::objects::extract(observation)?;
    let proposals = crate::objects::plans(plans)?;
    py.detach(move || -> Result<_, String> {
        let obs = serde_json::from_value(source).map_err(|error| error.to_string())?;
        ScenarioFactory::first_valid_plan(&obs, own_seed, &proposals)
    })
    .map_err(PyValueError::new_err)
}

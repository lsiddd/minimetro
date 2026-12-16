//! Linear descriptors of a proposed pickup, its return trip and the service left behind.
use super::pressure::Congestion;
use metro_sim::application::agent::{PublicObservation, plan_cost::PublicRoutePreview};
use metro_sim::game::commands::{ActionPlan, GameCommand};
use metro_sim::game::stations::Shape;
use std::collections::{HashMap, HashSet};

pub const DIM: usize = 33;

#[derive(Clone, Copy)]
pub(super) struct TrainPlacement {
    stock: f32,
    transfer: f32,
}

impl TrainPlacement {
    pub(super) fn from_offsets(stock: f64, transfer: f64) -> Self {
        let fraction = |offset: f64| (0.97 + offset).clamp(0., 1.) as f32;
        Self {
            stock: fraction(stock),
            transfer: fraction(transfer),
        }
    }
}
#[derive(Clone, Copy)]
enum Assignment {
    Service {
        train: Option<usize>,
        line: usize,
        from: u64,
        to: u64,
        destination: Option<u64>,
    },
    Carriage {
        line: usize,
    },
    Interchange {
        station: u64,
    },
}
#[derive(Default)]
pub struct Memory {
    last_line_edit: [Option<u64>; 7],
    last_train_move: HashMap<u64, u64>,
    last_pickup: HashMap<u64, u64>,
}
impl Memory {
    pub fn applied(&mut self, tick: u64, plan: &ActionPlan) {
        for action in &plan.actions {
            if let GameCommand::DeployTrainAt { to, .. } | GameCommand::MoveTrainTo { to, .. } =
                action
            {
                self.last_pickup.insert(*to, tick);
            }
            match action {
                GameCommand::SetLine { line, .. } | GameCommand::DeployTrainAt { line, .. }
                    if *line < self.last_line_edit.len() =>
                {
                    self.last_line_edit[*line] = Some(tick)
                }
                GameCommand::MoveTrainTo { line, train, .. }
                    if *line < self.last_line_edit.len() =>
                {
                    self.last_line_edit[*line] = Some(tick);
                    self.last_train_move.insert(*train, tick);
                }
                _ => {}
            }
        }
    }
}
#[derive(Clone, Default)]
struct StationDemand {
    service: [f32; 10],
    counts: [usize; 10],
    unmet: [f32; 10],
}
impl StationDemand {
    fn count_queue(&mut self, queue: &[Shape]) {
        for &shape in queue {
            let index = shape as usize;
            self.counts[index] += 1;
            self.unmet[index] += 1. / (1. + self.service[index]);
        }
    }

    fn pickup(&self, queue: &[Shape], shapes: u16) -> (f32, f32) {
        if shapes.is_power_of_two() {
            let index = shapes.trailing_zeros() as usize;
            return (self.counts[index] as f32, self.unmet[index]);
        }
        // Preserve FIFO summation when an existing route can serve several shapes.
        let mut count = 0;
        let mut unmet = 0.;
        for &shape in queue {
            if shapes & (1 << shape as u8) != 0 {
                count += 1;
                unmet += 1. / (1. + self.service[shape as usize]);
            }
        }
        (count as f32, unmet)
    }
}

struct VehicleStatus {
    onboard: f32,
    recently_moved: bool,
    near_station: Vec<bool>,
}
struct DispatchOptions<'a> {
    observation: &'a PublicObservation,
    weights: &'a [f64],
    memory: &'a Memory,
    demand: Vec<StationDemand>,
    vehicles: Vec<VehicleStatus>,
    serving_lines: Vec<usize>,
    line_service: Vec<f32>,
    choices: Vec<(f32, Assignment)>,
    fleet_sizes: Vec<usize>,
    nearest_train: Vec<f32>,
    congestion: Option<Congestion>,
}
impl DispatchOptions<'_> {
    fn candidate(
        &mut self,
        line: usize,
        origin: usize,
        from: usize,
        destination: Option<usize>,
        served_mask: u16,
        travel: f32,
    ) {
        let station = &self.observation.stations[origin];
        let weights = self.weights;
        let (boardable, unmet_demand) = self.demand[origin].pickup(&station.queue, served_mask);
        let queue_length = station.queue.len() as f32;
        let pressure = station.pressure;
        let train_distance = self.nearest_train[origin].min(1000.);
        let redraw = destination.is_some();
        let lost_service = if redraw { self.line_service[line] } else { 0. };
        let old_line = &self.observation.lines[line];
        let other_station = destination.map(|k| &self.observation.stations[k]);
        // Columns 0..20 of the trained checkpoint describe the origin and route.
        // Columns 20..27 compare vehicles for the same pickup and route.
        let mut features = [0f32; 20];
        features[0] = 1.;
        features[1] = boardable / 4.;
        features[2] = queue_length / 6.;
        features[3] = pressure;
        features[4] = pressure * boardable / 5.;
        features[5] = unmet_demand / 4.;
        features[6] = unmet_demand * pressure / 4.;
        features[7] = travel / 20.;
        features[8] = boardable / (1. + travel / 10.) / 4.;
        features[9] = destination.map_or(0., |k| {
            self.demand[k].counts[station.shape as usize] as f32 / 4.
        });
        features[10] = redraw as u8 as f32;
        features[11] = lost_service;
        features[12] = old_line.stops.len() as f32 * redraw as u8 as f32 / 5.;
        features[13] = (self.serving_lines[origin] == 0) as u8 as f32;
        features[14] = train_distance / (train_distance + 160.);
        features[15] = (old_line.stops.is_empty()) as u8 as f32;
        features[16] = if station.interchange {
            queue_length / 18.
        } else {
            queue_length / 6.
        };
        features[17] = f32::from(station.shape == Shape::Circle) * boardable / 5.;
        features[18] = f32::from(
            self.memory.last_line_edit[line]
                .is_some_and(|tick| self.observation.tick.saturating_sub(tick) < 600),
        );
        features[19] = boardable.min(6.) / 6.;
        let base = features
            .iter()
            .zip(weights)
            .map(|(&a, &b)| a * (b as f32))
            .sum::<f32>();
        let base = self.congestion.as_ref().map_or(base, |c| {
            c.service_score(base, origin, line, boardable, redraw)
        });
        let mut push = |train: Option<usize>, extra: f32| {
            let score = base + extra;
            if score > 0. {
                self.choices.push((
                    score,
                    Assignment::Service {
                        train,
                        line,
                        from: self.observation.stations[from].id,
                        to: station.id,
                        destination: other_station.map(|d| d.id),
                    },
                ))
            }
        };
        if self.observation.stock.locomotives > 0 && self.fleet_sizes[line] < 4 {
            push(None, weights[20] as f32);
        }
        for (index, train) in self.observation.trains.iter().enumerate() {
            if train.line != line && self.fleet_sizes[line] >= 4 {
                continue;
            }
            let status = &self.vehicles[index];
            let onboard = status.onboard;
            let extra = weights[21] as f32 * onboard / 6.
                + weights[22] as f32 * if train.line == line { 1. } else { 0. }
                + weights[23] as f32
                    * if train.line == line && status.near_station[origin] {
                        1.
                    } else {
                        0.
                    }
                + weights[24] as f32 * f32::from(status.recently_moved)
                + weights[25] as f32
                    * (if !redraw || line != train.line {
                        self.line_service[train.line] / self.fleet_sizes[train.line].max(1) as f32
                    } else {
                        0.
                    })
                + weights[26] as f32 * boardable.min(6. * (1 + train.carriages) as f32) / 6.;
            let extra = self.congestion.as_ref().map_or(extra, |c| {
                c.vehicle_score(extra, origin, train.line, line, onboard, redraw)
            });
            push(Some(index), extra);
        }
    }
}

pub(super) fn choose(
    observation: &PublicObservation,
    weights: &[f64],
    refused: &HashSet<String>,
    memory: &Memory,
    preview: &PublicRoutePreview,
    placement: TrainPlacement,
) -> ActionPlan {
    if !observation.upgrade_offers.is_empty() {
        let index = observation
            .upgrade_offers
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| {
                let v = |s: &str| match s {
                    "Line" => weights[27],
                    "Carriage" => weights[28],
                    "Tunnels" => weights[29],
                    _ => 0.,
                };
                v(a).total_cmp(&v(b)).then_with(|| ib.cmp(ia))
            })
            .unwrap()
            .0;
        return ActionPlan {
            actions: vec![GameCommand::ChooseUpgrade { index }],
        };
    }
    let station_count = observation.stations.len();
    let indices: HashMap<_, _> = observation
        .stations
        .iter()
        .enumerate()
        .map(|(i, s)| (s.id, i))
        .collect();
    let travel_times: Vec<Vec<_>> = observation
        .stations
        .iter()
        .map(|a| {
            observation
                .stations
                .iter()
                .map(|b| (a.x - b.x).hypot(a.y - b.y) / 65. + 3.)
                .collect()
        })
        .collect();
    let lines: Vec<Vec<usize>> = observation
        .lines
        .iter()
        .map(|line| {
            line.stops
                .iter()
                .filter_map(|id| indices.get(id).copied())
                .collect()
        })
        .collect();
    let masks: Vec<u16> = lines
        .iter()
        .map(|stops| {
            stops
                .iter()
                .fold(0u16, |m, &k| m | (1 << observation.stations[k].shape as u8))
        })
        .collect();
    let fleet_sizes: Vec<_> = (0..lines.len())
        .map(|i| observation.trains.iter().filter(|t| t.line == i).count())
        .collect();
    let congestion = Congestion::new(
        &weights[DIM..],
        observation,
        &memory.last_pickup,
        &lines,
        &fleet_sizes,
    );
    let mut options = DispatchOptions {
        observation,
        weights,
        memory,
        demand: vec![StationDemand::default(); station_count],
        vehicles: observation
            .trains
            .iter()
            .map(|t| VehicleStatus {
                onboard: t.passengers.iter().map(Vec::len).sum::<usize>() as f32,
                recently_moved: memory
                    .last_train_move
                    .get(&t.id)
                    .is_some_and(|&tick| observation.tick.saturating_sub(tick) < 600),
                near_station: observation
                    .stations
                    .iter()
                    .map(|s| (t.x - s.x).hypot(t.y - s.y) < 100.)
                    .collect(),
            })
            .collect(),
        serving_lines: vec![0; station_count],
        line_service: vec![0.; lines.len()],
        choices: Vec::new(),
        fleet_sizes,
        nearest_train: vec![1000.; station_count],
        congestion,
    };
    for (line_index, stops) in lines.iter().enumerate() {
        if stops.len() < 2 || options.fleet_sizes[line_index] == 0 {
            continue;
        }
        let travel: f32 = stops.windows(2).map(|a| travel_times[a[0]][a[1]]).sum();
        let rate = options.fleet_sizes[line_index] as f32 * 24. / travel.max(3.);
        for &k in stops {
            let station = &observation.stations[k];
            options.serving_lines[k] += 1;
            options.nearest_train[k] = observation
                .trains
                .iter()
                .filter(|t| t.line == line_index)
                .fold(options.nearest_train[k], |a, t| {
                    a.min((t.x - station.x).hypot(t.y - station.y))
                });
            options.line_service[line_index] += (station
                .queue
                .iter()
                .filter(|&&d| masks[line_index] & (1 << d as u8) != 0)
                .count() as f32
                / 4.
                + 0.2)
                * rate
                / (1. + rate);
            for j in 0..10 {
                if masks[line_index] & (1 << j) != 0 {
                    options.demand[k].service[j] += rate;
                }
            }
        }
    }
    for (demand, station) in options.demand.iter_mut().zip(&observation.stations) {
        demand.count_queue(&station.queue);
    }
    let mut used_empty_line = false;
    for (line_index, stops) in lines.iter().enumerate() {
        if stops.len() != observation.lines[line_index].stops.len() {
            continue;
        }
        if stops.is_empty() {
            if used_empty_line {
                continue;
            }
            used_empty_line = true;
        }
        if stops.len() >= 2 {
            let trip = stops
                .windows(2)
                .map(|a| travel_times[a[0]][a[1]])
                .sum::<f32>();
            for (pos, &origin) in stops.iter().enumerate() {
                let from = if pos > 0 { stops[pos - 1] } else { stops[1] };
                options.candidate(line_index, origin, from, None, masks[line_index], trip / 2.);
            }
            if options.fleet_sizes[line_index] > 0 && observation.stock.carriages > 0 {
                options.choices.push((
                    (weights[30] as f32) * (1. + options.line_service[line_index]),
                    Assignment::Carriage { line: line_index },
                ));
            }
        }
        for (origin, destinations) in travel_times.iter().enumerate() {
            for (dest, &travel) in destinations.iter().enumerate() {
                if dest == origin
                    || (stops.len() == 2 && stops.contains(&origin) && stops.contains(&dest))
                {
                    continue;
                }
                // Enumerate every ordered pair. Geometry and fleet constraints are applied separately.
                options.candidate(
                    line_index,
                    origin,
                    dest,
                    Some(dest),
                    1 << observation.stations[dest].shape as u8,
                    travel,
                );
            }
        }
    }
    if observation.stock.interchanges > 0 {
        for (index, s) in observation.stations.iter().enumerate() {
            if !s.interchange {
                let score = weights[31] as f32 * s.pressure
                    + weights[32] as f32 * (s.queue.len() as f32 / 6.);
                let score = options.congestion.as_ref().map_or(score, |c| {
                    c.interchange_score(
                        score,
                        index,
                        observation.stock.interchanges,
                        options.serving_lines[index] == 0,
                    )
                });
                options
                    .choices
                    .push((score, Assignment::Interchange { station: s.id }));
            }
        }
    }
    options.choices.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let mut invalid = HashSet::new();
    for (score, assignment) in options.choices {
        if score <= 0. {
            break;
        }
        let actions = match assignment {
            Assignment::Interchange { station } => {
                vec![GameCommand::InstallInterchange { station }]
            }
            Assignment::Carriage { line } => vec![GameCommand::AttachCarriage { line }],
            Assignment::Service {
                train,
                line,
                from,
                to,
                destination,
            } => {
                let mut actions = Vec::with_capacity(2);
                if let Some(dest) = destination {
                    let key = (line, to, dest);
                    if invalid.contains(&key) {
                        continue;
                    }
                    let ids = vec![to, dest];
                    if !preview.fast_allows_line(line, &ids, false)
                        || !preview.allows_line(line, &ids, false)
                    {
                        invalid.insert(key);
                        continue;
                    }
                    actions.push(GameCommand::SetLine {
                        line,
                        stops: ids,
                        closed: false,
                    });
                }
                actions.push(match train {
                    None => GameCommand::DeployTrainAt {
                        line,
                        from,
                        to,
                        fraction: placement.stock,
                    },
                    Some(i) => GameCommand::MoveTrainTo {
                        train: observation.trains[i].id,
                        line,
                        from,
                        to,
                        fraction: placement.transfer,
                    },
                });
                actions
            }
        };
        let plan = ActionPlan { actions };
        if refused.is_empty() || !refused.contains(&serde_json::to_string(&plan).unwrap()) {
            return plan;
        }
    }
    ActionPlan {
        actions: vec![GameCommand::Wait],
    }
}

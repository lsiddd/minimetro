//! Device-independent, synchronous commands and bounded atomic edit plans.
//!
//! Public IDs belong to the simulation, rather than the ECS allocator. Planning
//! validates a small staging model first; publication never advances time.
use crate::game::{
    allocation::LineLoad,
    fleet::{Fleet, RollingStock, StockReservations, TrainTrail},
    geometry::TrackPath,
    interchanges::{INTERCHANGE_DWELL, Interchange, InterchangeStock},
    maps::{CityMap, MapSelection},
    modes::{GameMode, ModeSelection},
    network::{Line, Network},
    passengers::{Onboard, StationQueue, TRAIN_CAPACITY},
    progression::WeeklyProgress,
    simulation::{RailLeg, RetiringTrain, STATION_DWELL, Train, TrainArrived},
    state::{GameResult, GameState, command_state},
    stations::Station,
    terrain::{Terrain, TunnelBudget, TunnelError},
    transfers::{PendingTransfer, RailPlacement},
};
use bevy::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

pub const MAX_PLAN_ACTIONS: usize = 3;

#[derive(Component, Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[component(immutable)]
pub struct ObjectId(pub u64);

/// Preserve this allocator and the ObjectId components when forking a simulation.
#[derive(Resource, Clone, Debug, Serialize, Deserialize)]
pub struct ObjectIds {
    next_id: u64,
}
impl Default for ObjectIds {
    fn default() -> Self {
        Self { next_id: 1 }
    }
}
impl ObjectIds {
    pub fn valid_after(&self, highest: u64) -> bool {
        self.next_id > highest && self.next_id < u64::MAX
    }
    fn allocate(&mut self) -> Result<ObjectId, String> {
        let id = self.next_id;
        self.next_id = id.checked_add(1).ok_or("Object ID space exhausted")?;
        Ok(ObjectId(id))
    }
}

/// Query states belong to one World and survive the per-tick public-ID sync.
/// Reusing archetype metadata avoids rebuilding three queries every fixed tick.
#[derive(Resource)]
struct ObjectIdQueries {
    assigned: QueryState<&'static ObjectId>,
    stations: QueryState<(Entity, &'static Station), Without<ObjectId>>,
    trains: QueryState<(Entity, &'static Train), Without<ObjectId>>,
}

#[derive(Resource)]
struct ObjectIdChanges(bool, u64);

fn track_object_id_changes(world: &mut World) {
    if world.contains_resource::<ObjectIdChanges>() {
        return;
    }
    world.insert_resource(ObjectIdChanges(true, 0));
    world.add_observer(
        |_: On<Add<Station>>, mut changed: ResMut<ObjectIdChanges>| {
            changed.0 = true;
        },
    );
    world.add_observer(|_: On<Add<Train>>, mut changed: ResMut<ObjectIdChanges>| {
        changed.0 = true;
    });
    world.add_observer(
        |_: On<Insert<ObjectId>>, mut changed: ResMut<ObjectIdChanges>| {
            changed.0 = true;
        },
    );
    world.add_observer(
        |_: On<Remove<ObjectId>>, mut changed: ResMut<ObjectIdChanges>| {
            changed.0 = true;
        },
    );
}
impl FromWorld for ObjectIdQueries {
    fn from_world(world: &mut World) -> Self {
        Self {
            assigned: world.query(),
            stations: world.query_filtered(),
            trains: world.query_filtered(),
        }
    }
}

/// Assign missing IDs once. Geometry orders pre-existing stations independently
/// of ECS allocation; subsequent snapshots retain the assigned components.
pub fn sync_object_ids(world: &mut World) {
    track_object_id_changes(world);
    if !world.resource::<ObjectIdChanges>().0
        && world
            .get_resource::<ObjectIds>()
            .is_some_and(|ids| ids.next_id > world.resource::<ObjectIdChanges>().1)
    {
        return;
    }
    world.init_resource::<ObjectIds>();
    world.init_resource::<ObjectIdQueries>();
    let (highest, mut missing_stations, mut missing_trains) =
        world.resource_scope(|world, mut queries: Mut<ObjectIdQueries>| {
            let highest = queries
                .assigned
                .iter(world)
                .map(|id| id.0)
                .max()
                .unwrap_or(0);
            let stations = queries
                .stations
                .iter(world)
                .map(|(entity, station)| (entity, station.position))
                .collect::<Vec<_>>();
            let trains = queries
                .trains
                .iter(world)
                .map(|(entity, train)| (entity, train.line, train.distance))
                .collect::<Vec<_>>();
            (highest, stations, trains)
        });
    let next = highest.saturating_add(1).max(1);
    missing_stations.sort_by(|a, b| a.1.x.total_cmp(&b.1.x).then(a.1.y.total_cmp(&b.1.y)));
    missing_trains.sort_by(|a, b| a.1.cmp(&b.1).then(a.2.total_cmp(&b.2)));
    let missing = missing_stations
        .into_iter()
        .map(|(entity, _)| entity)
        .chain(missing_trains.into_iter().map(|(entity, _, _)| entity));
    world.resource_mut::<ObjectIds>().next_id = world.resource::<ObjectIds>().next_id.max(next);
    for entity in missing {
        let Ok(id) = world.resource_mut::<ObjectIds>().allocate() else {
            return;
        };
        world.entity_mut(entity).insert(id);
    }
    world.resource_mut::<ObjectIdChanges>().0 = false;
    world.resource_mut::<ObjectIdChanges>().1 =
        world.resource::<ObjectIds>().next_id.saturating_sub(1);
}

pub fn object_id(world: &World, entity: Entity) -> Option<u64> {
    world.get::<ObjectId>(entity).map(|id| id.0)
}

pub fn entity_for(world: &mut World, id: u64) -> Option<Entity> {
    sync_object_ids(world);
    world
        .query::<(Entity, &ObjectId)>()
        .iter(world)
        .find_map(|(entity, object)| (object.0 == id).then_some(entity))
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum GameCommand {
    Wait,
    SetLine {
        line: usize,
        stops: Vec<u64>,
        closed: bool,
    },
    DeployTrain {
        line: usize,
    },
    RecallTrain {
        line: usize,
    },
    AttachCarriage {
        line: usize,
    },
    MoveTrain {
        train: u64,
        line: usize,
    },
    MoveCarriage {
        train: u64,
        index: usize,
        target: u64,
    },
    InstallInterchange {
        station: u64,
    },
    ChooseUpgrade {
        index: usize,
    },
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActionPlan {
    pub actions: Vec<GameCommand>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandOutcome {
    pub accepted: bool,
    pub applied: usize,
    pub reason: Option<String>,
}
impl CommandOutcome {
    fn rejected(reason: String) -> Self {
        Self {
            accepted: false,
            applied: 0,
            reason: Some(reason),
        }
    }
}

/// Used by pointer previews and agent plans, including occupied former rails.
pub fn validate_line_edit(
    network: &Network,
    index: usize,
    line: &Line,
    mode: GameMode,
) -> Result<(), String> {
    if index >= network.unlocked
        || index >= network.lines.len()
        || line.stops.len() == 1
        || (line.closed && line.stops.len() < 3)
        || line.stops.iter().collect::<HashSet<_>>().len() != line.stops.len()
    {
        return Err("Invalid line or repeated stations".into());
    }
    for (a, b) in line.connections() {
        let shared = network
            .lines
            .iter()
            .enumerate()
            .filter(|(i, other)| *i != index && crate::game::tracks::connects(other, a, b))
            .count();
        if shared >= 4 {
            return Err("At most four lines may share the same connection".into());
        }
    }
    if !mode.allows_line_change(&network.lines[index], line) {
        return Err("Game mode forbids this route change".into());
    }
    Ok(())
}

/// Exact tunnel accounting is shared by pointer previews and agent plans.
pub fn validate_tunnel_budget(
    network: &Network,
    index: usize,
    line: &Line,
    terrain: &Terrain,
    budget: &TunnelBudget,
    positions: &HashMap<Entity, Vec2>,
    occupied: &[(usize, Entity, Entity, TrackPath)],
) -> Result<(), TunnelError> {
    if index >= network.lines.len() {
        return Err(TunnelError {
            required: usize::MAX,
            total: budget.total,
        });
    }
    if validate_line_edit(network, index, line, GameMode::Normal).is_err()
        || !crate::game::tracks::valid_route_geometry(network, index, line, positions)
    {
        return Err(TunnelError {
            required: usize::MAX,
            total: budget.total,
        });
    }
    let required = crate::game::terrain::allocations(
        terrain,
        network,
        Some((index, line)),
        positions,
        occupied,
    )
    .len();
    if required > budget.total {
        Err(TunnelError {
            required,
            total: budget.total,
        })
    } else {
        Ok(())
    }
}

#[derive(Clone)]
struct Vehicle {
    entity: Option<Entity>,
    id: ObjectId,
    line: usize,
    carriages: usize,
    retiring: bool,
    pending: Option<PendingTransfer>,
}

#[derive(Clone)]
struct Stage {
    network: Network,
    fleet: Fleet,
    weekly: WeeklyProgress,
    tunnels: TunnelBudget,
    interchanges: InterchangeStock,
    ids: ObjectIds,
    mode: GameMode,
    city: CityMap,
    state: GameState,
    defeated: bool,
    held: StockReservations,
    stations: HashMap<u64, Entity>,
    positions: HashMap<Entity, Vec2>,
    installed: HashSet<Entity>,
    vehicles: Vec<Vehicle>,
    occupied: Vec<(usize, Entity, Entity, TrackPath)>,
    terrain: Terrain,
}

enum Prepared {
    Line,
    Spawn {
        id: ObjectId,
        train: Train,
        leg: RailLeg,
        trail: TrainTrail,
    },
    Recall(ObjectId),
    Attach(ObjectId),
    Transfer(Entity, PendingTransfer),
    Interchange(Entity),
    Upgrade,
    Wait,
}

impl Stage {
    fn capture(world: &mut World) -> Result<Self, String> {
        let required = [
            world.contains_resource::<Network>(),
            world.contains_resource::<Fleet>(),
            world.contains_resource::<WeeklyProgress>(),
            world.contains_resource::<TunnelBudget>(),
            world.contains_resource::<InterchangeStock>(),
            world.contains_resource::<ModeSelection>(),
            world.contains_resource::<MapSelection>(),
            world.contains_resource::<Terrain>(),
            world.contains_resource::<State<GameState>>(),
            world.contains_resource::<NextState<GameState>>(),
            world.contains_resource::<GameResult>(),
            world.contains_resource::<StockReservations>(),
            world.contains_resource::<Messages<TrainArrived>>(),
        ];
        if required.contains(&false) {
            return Err("Incomplete simulation resources".into());
        }
        sync_object_ids(world);
        let stations = world
            .query::<(Entity, &Station, &ObjectId)>()
            .iter(world)
            .map(|(entity, _, id)| (id.0, entity))
            .collect::<HashMap<_, _>>();
        let station_count = world.query::<&Station>().iter(world).count();
        if world
            .query_filtered::<Entity, (With<Station>, Without<StationQueue>)>()
            .iter(world)
            .next()
            .is_some()
        {
            return Err("Incomplete station components".into());
        }
        let positions: HashMap<Entity, Vec2> = world
            .query::<(Entity, &Station)>()
            .iter(world)
            .map(|(entity, station)| (entity, station.position))
            .collect();
        let installed = world
            .query_filtered::<Entity, With<Interchange>>()
            .iter(world)
            .collect();
        let mut vehicles = Vec::new();
        let mut occupied = Vec::new();
        for (entity, train, id, leg, stock, onboard, retiring, pending) in world
            .query::<(
                Entity,
                &Train,
                &ObjectId,
                Option<&RailLeg>,
                Option<&RollingStock>,
                Option<&Onboard>,
                Option<&RetiringTrain>,
                Option<&PendingTransfer>,
            )>()
            .iter(world)
        {
            let (Some(leg), Some(stock), Some(_)) = (leg, stock, onboard) else {
                return Err("Incomplete train components".into());
            };
            occupied.push((train.line, leg.from, leg.to, leg.path.clone()));
            vehicles.push(Vehicle {
                entity: Some(entity),
                id: *id,
                line: train.line,
                carriages: stock.carriages,
                retiring: retiring.is_some(),
                pending: pending.copied(),
            });
        }
        vehicles.sort_by_key(|vehicle| vehicle.id.0);
        let mut unique = stations.keys().copied().collect::<HashSet<_>>();
        if stations.len() != station_count
            || unique.contains(&0)
            || vehicles
                .iter()
                .any(|v| v.id.0 == 0 || !unique.insert(v.id.0))
        {
            return Err("Duplicate simulation object IDs".into());
        }
        let network = world.resource::<Network>();
        if network.unlocked == 0
            || network.unlocked > network.lines.len()
            || network.selected >= network.unlocked
            || network
                .lines
                .iter()
                .flat_map(|line| &line.stops)
                .any(|entity| !positions.contains_key(entity))
        {
            return Err("Incomplete network objects".into());
        }
        Ok(Self {
            network: world.resource::<Network>().clone(),
            fleet: world.resource::<Fleet>().clone(),
            weekly: world.resource::<WeeklyProgress>().clone(),
            tunnels: world.resource::<TunnelBudget>().clone(),
            interchanges: world.resource::<InterchangeStock>().clone(),
            ids: world.resource::<ObjectIds>().clone(),
            mode: world.resource::<ModeSelection>().active,
            city: world.resource::<MapSelection>().active,
            state: command_state(
                world.resource::<State<GameState>>(),
                world.resource::<NextState<GameState>>(),
            ),
            defeated: world.resource::<GameResult>().station.is_some(),
            held: *world.resource::<StockReservations>(),
            stations,
            positions,
            installed,
            vehicles,
            occupied,
            terrain: world.resource::<Terrain>().clone(),
        })
    }

    fn editable(&self) -> bool {
        matches!(self.state, GameState::Playing | GameState::Paused)
            && !self.defeated
            && self.weekly.offers.is_none()
    }
    fn active_line(&self, line: usize) -> bool {
        line < self.network.unlocked
            && self
                .network
                .lines
                .get(line)
                .is_some_and(|l| l.stops.len() >= 2)
    }
    fn load_allows(&self, line: usize, source: Option<&Vehicle>) -> bool {
        let mut load = LineLoad::default();
        for train in &self.vehicles {
            load.reserve(train.line);
            if source.is_none_or(|source| source.id != train.id)
                && let Some(PendingTransfer::Locomotive(Some(target))) = train.pending
                && target.line != train.line
            {
                load.reserve(target.line);
            }
        }
        load.allows_for_city(line, source.map(|v| v.line), self.mode, self.city)
    }
    fn can_attach(&self, train: &Vehicle) -> bool {
        self.active_line(train.line) && !train.retiring && train.pending.is_none()
    }
    fn placement(&self, line: usize, count: usize) -> Result<(Train, RailLeg, TrainTrail), String> {
        if !self.active_line(line) {
            return Err("Line has fewer than two stations".into());
        }
        let route = &self.network.lines[line];
        let start = if count % 2 == 1 {
            route.stops.len() / 2
        } else {
            0
        };
        let mut direction = if !route.closed && count % 2 == 1 {
            -1
        } else {
            1
        };
        let from = route.stops[start];
        let to = crate::game::simulation::next_stop(route, from, &mut direction)
            .ok_or("Invalid train placement")?;
        let path = crate::game::tracks::path_for(&self.network, line, from, to, |entity| {
            self.positions.get(&entity).copied()
        })
        .ok_or("Missing station geometry")?;
        let (point, angle) = path.sample(0.);
        let mut trail = TrainTrail::default();
        trail.record(0., point, angle);
        Ok((
            Train {
                line,
                distance: 0.,
                direction,
                dwell: if self.installed.contains(&from) {
                    INTERCHANGE_DWELL
                } else {
                    STATION_DWELL
                },
            },
            RailLeg { from, to, path },
            trail,
        ))
    }
    fn prepare(&mut self, action: &GameCommand) -> Result<Prepared, String> {
        if matches!(action, GameCommand::Wait) {
            return Ok(Prepared::Wait);
        }
        if let GameCommand::ChooseUpgrade { index } = *action {
            if self.state != GameState::Upgrade
                || self.defeated
                || !self.weekly.choose_for_city(
                    index,
                    &mut self.fleet,
                    &mut self.network,
                    &mut self.tunnels,
                    &mut self.interchanges,
                    self.city,
                )
            {
                return Err("Upgrade is not available".into());
            }
            self.state = if self.weekly.offers.is_some() {
                GameState::Upgrade
            } else {
                GameState::Playing
            };
            return Ok(Prepared::Upgrade);
        }
        if !self.editable() {
            return Err("Session does not allow edits".into());
        }
        match action {
            GameCommand::SetLine {
                line,
                stops,
                closed,
            } => {
                if *line >= self.network.unlocked
                    || *line >= self.network.lines.len()
                    || stops.len() == 1
                    || (*closed && stops.len() < 3)
                    || stops.len() > self.stations.len()
                    || stops.iter().collect::<HashSet<_>>().len() != stops.len()
                {
                    return Err("Invalid line or repeated stations".into());
                }
                let route = Line {
                    stops: stops
                        .iter()
                        .map(|id| {
                            self.stations
                                .get(id)
                                .copied()
                                .ok_or_else(|| format!("Unknown station {id}"))
                        })
                        .collect::<Result<_, _>>()?,
                    closed: *closed,
                };
                validate_line_edit(&self.network, *line, &route, self.mode)?;
                validate_tunnel_budget(
                    &self.network,
                    *line,
                    &route,
                    &self.terrain,
                    &self.tunnels,
                    &self.positions,
                    &self.occupied,
                )
                .map_err(|e| {
                    format!("Route needs {} tunnels; {} available", e.required, e.total)
                })?;
                self.network.lines[*line] = route;
                Ok(Prepared::Line)
            }
            GameCommand::DeployTrain { line } => {
                if self.vehicles.len() + self.held.locomotives >= self.fleet.locomotives
                    || !self.load_allows(*line, None)
                {
                    return Err("No locomotive or line slot available".into());
                }
                let count = self.vehicles.iter().filter(|v| v.line == *line).count();
                let (train, leg, trail) = self.placement(*line, count)?;
                let id = self.ids.allocate()?;
                self.occupied
                    .push((*line, leg.from, leg.to, leg.path.clone()));
                self.vehicles.push(Vehicle {
                    entity: None,
                    id,
                    line: *line,
                    carriages: 0,
                    retiring: false,
                    pending: None,
                });
                self.fleet.serviced.insert(*line);
                Ok(Prepared::Spawn {
                    id,
                    train,
                    leg,
                    trail,
                })
            }
            GameCommand::RecallTrain { line } => {
                if self.mode == GameMode::Extreme {
                    return Err("Extreme mode forbids recalling trains".into());
                }
                let train = self
                    .vehicles
                    .iter_mut()
                    .rev()
                    .find(|v| v.line == *line && !v.retiring && v.pending.is_none())
                    .ok_or("No train can be recalled")?;
                train.retiring = true;
                Ok(Prepared::Recall(train.id))
            }
            GameCommand::AttachCarriage { line } => {
                if self.vehicles.iter().map(|v| v.carriages).sum::<usize>() + self.held.carriages
                    >= self.fleet.carriages
                {
                    return Err("No carriage available".into());
                }
                let target = self
                    .vehicles
                    .iter()
                    .filter(|v| v.line == *line && self.can_attach(v))
                    .min_by_key(|v| (v.carriages, v.id.0))
                    .map(|v| v.id)
                    .ok_or("No train can accept a carriage")?;
                let train = self.vehicles.iter_mut().find(|v| v.id == target).unwrap();
                train.carriages += 1;
                Ok(Prepared::Attach(train.id))
            }
            GameCommand::MoveTrain { train, line } => {
                if self.mode == GameMode::Extreme {
                    return Err("Extreme mode forbids moving trains".into());
                }
                let source = self
                    .vehicles
                    .iter()
                    .find(|v| {
                        v.id.0 == *train && v.entity.is_some() && !v.retiring && v.pending.is_none()
                    })
                    .ok_or("Train cannot be moved")?;
                if !self.load_allows(*line, Some(source)) {
                    return Err("Target line is full".into());
                }
                let entity = source.entity.unwrap();
                let (placement, leg, _) = self.placement(*line, 0)?;
                let target = RailPlacement {
                    line: *line,
                    from: leg.from,
                    to: leg.to,
                    distance: placement.distance,
                };
                let transfer = PendingTransfer::Locomotive(Some(target));
                self.vehicles
                    .iter_mut()
                    .find(|v| v.id.0 == *train)
                    .unwrap()
                    .pending = Some(transfer);
                Ok(Prepared::Transfer(entity, transfer))
            }
            GameCommand::MoveCarriage {
                train,
                index,
                target,
            } => {
                if self.mode == GameMode::Extreme {
                    return Err("Extreme mode forbids moving carriages".into());
                }
                let source = self
                    .vehicles
                    .iter()
                    .find(|v| {
                        v.id.0 == *train
                            && v.entity.is_some()
                            && !v.retiring
                            && v.pending.is_none()
                            && *index > 0
                            && *index <= v.carriages
                    })
                    .ok_or("Carriage cannot be moved")?;
                let source_entity = source.entity.unwrap();
                let target = self
                    .vehicles
                    .iter()
                    .find(|v| {
                        v.id.0 == *target
                            && v.id.0 != *train
                            && v.entity.is_some()
                            && self.can_attach(v)
                    })
                    .and_then(|v| v.entity)
                    .ok_or("Target train cannot accept the carriage")?;
                let transfer = PendingTransfer::Carriage {
                    index: *index,
                    target: Some(target),
                };
                self.vehicles
                    .iter_mut()
                    .find(|v| v.id.0 == *train)
                    .unwrap()
                    .pending = Some(transfer);
                Ok(Prepared::Transfer(source_entity, transfer))
            }
            GameCommand::InstallInterchange { station } => {
                let entity = *self.stations.get(station).ok_or("Unknown station")?;
                if self.installed.len() >= self.interchanges.total || !self.installed.insert(entity)
                {
                    return Err("No interchange available at this station".into());
                }
                Ok(Prepared::Interchange(entity))
            }
            GameCommand::Wait | GameCommand::ChooseUpgrade { .. } => unreachable!(),
        }
    }
}

fn staged(world: &mut World, plan: &ActionPlan) -> Result<(Stage, Vec<Prepared>), String> {
    if plan.actions.len() > MAX_PLAN_ACTIONS {
        return Err("A plan may contain at most three actions".into());
    }
    let mut stage = Stage::capture(world)?;
    let prepared = plan
        .actions
        .iter()
        .enumerate()
        .map(|(index, action)| {
            stage
                .prepare(action)
                .map_err(|reason| format!("Action {index}: {reason}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((stage, prepared))
}

fn trivial_outcome(plan: &ActionPlan) -> Option<CommandOutcome> {
    if plan.actions.len() > MAX_PLAN_ACTIONS {
        Some(CommandOutcome::rejected(
            "A plan may contain at most three actions".into(),
        ))
    } else if plan
        .actions
        .iter()
        .all(|action| matches!(action, GameCommand::Wait))
    {
        Some(CommandOutcome {
            accepted: true,
            applied: plan.actions.len(),
            reason: None,
        })
    } else {
        None
    }
}

/// Test the same sequential staging rules without publishing edits.
pub fn validate_plan(world: &mut World, plan: &ActionPlan) -> CommandOutcome {
    if let Some(mut outcome) = trivial_outcome(plan) {
        outcome.applied = 0;
        return outcome;
    }
    match staged(world, plan) {
        Ok(_) => CommandOutcome {
            accepted: true,
            applied: 0,
            reason: None,
        },
        Err(reason) => CommandOutcome::rejected(reason),
    }
}

pub fn apply_plan(world: &mut World, plan: &ActionPlan) -> CommandOutcome {
    if let Some(outcome) = trivial_outcome(plan) {
        return outcome;
    }
    let (stage, prepared) = match staged(world, plan) {
        Ok(value) => value,
        Err(reason) => return CommandOutcome::rejected(reason),
    };
    let changed_network = prepared
        .iter()
        .any(|p| matches!(p, Prepared::Line | Prepared::Upgrade));
    let changed_fleet = prepared
        .iter()
        .any(|p| matches!(p, Prepared::Spawn { .. } | Prepared::Upgrade));
    let upgraded = prepared.iter().any(|p| matches!(p, Prepared::Upgrade));
    if changed_network {
        world.insert_resource(stage.network);
    }
    if changed_fleet {
        world.insert_resource(stage.fleet);
    }
    if upgraded {
        world.insert_resource(stage.weekly);
        world.insert_resource(stage.tunnels);
        world.insert_resource(stage.interchanges);
        world
            .resource_mut::<NextState<GameState>>()
            .set(stage.state);
    }
    for operation in prepared {
        match operation {
            Prepared::Spawn {
                id,
                train,
                leg,
                trail,
            } => {
                let station = leg.from;
                let (point, angle) = leg.path.sample(0.);
                let entity = world
                    .spawn((
                        id,
                        train,
                        leg,
                        trail,
                        Transform::from_translation(point.extend(4.))
                            .with_rotation(Quat::from_rotation_z(angle)),
                    ))
                    .id();
                world.write_message(TrainArrived {
                    train: entity,
                    station,
                });
            }
            Prepared::Recall(id) => {
                let entity = entity_for(world, id.0).expect("Validated train was published");
                let mut train = world.get_mut::<Train>(entity).unwrap();
                if train.distance < 0.001 {
                    train.dwell = train.dwell.max(STATION_DWELL);
                }
                world
                    .entity_mut(entity)
                    .insert(RetiringTrain { redeploy: false });
            }
            Prepared::Attach(id) => {
                let entity = entity_for(world, id.0).expect("Validated train was published");
                let count = {
                    let mut stock = world.get_mut::<RollingStock>(entity).unwrap();
                    stock.carriages += 1;
                    stock.carriages
                };
                world.get_mut::<Onboard>(entity).unwrap().capacity = TRAIN_CAPACITY * (1 + count);
            }
            Prepared::Transfer(entity, transfer) => {
                world.entity_mut(entity).insert(transfer);
            }
            Prepared::Interchange(entity) => {
                let capacity = world
                    .resource::<MapSelection>()
                    .active
                    .rules()
                    .interchange_capacity;
                world.get_mut::<StationQueue>(entity).unwrap().capacity = capacity;
                for (mut train, leg) in world.query::<(&mut Train, &RailLeg)>().iter_mut(world) {
                    if train.dwell > 0.
                        && ((train.distance < 0.001 && leg.from == entity)
                            || (train.distance >= leg.path.length() && leg.to == entity))
                    {
                        train.dwell *= INTERCHANGE_DWELL / STATION_DWELL;
                    }
                }
                world.entity_mut(entity).insert(Interchange);
            }
            Prepared::Line | Prepared::Upgrade | Prepared::Wait => {}
        }
    }
    world.insert_resource(stage.ids);
    CommandOutcome {
        accepted: true,
        applied: plan.actions.len(),
        reason: None,
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ActionMask {
    pub wait: bool,
    pub set_line: Vec<usize>,
    pub deploy_train: Vec<usize>,
    pub recall_train: Vec<usize>,
    pub attach_carriage: Vec<usize>,
    pub move_train: Vec<TrainMoveMask>,
    pub move_carriage: Vec<CarriageMoveMask>,
    pub install_interchange: Vec<u64>,
    pub choose_upgrade: Vec<usize>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrainMoveMask {
    pub train: u64,
    pub lines: Vec<usize>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CarriageMoveMask {
    pub train: u64,
    pub index: usize,
    pub targets: Vec<u64>,
}

/// Exact single-command availability. SetLine lists editable line indices;
/// proposed stop sequences still require validate_plan, including tunnel checks.
pub fn public_action_mask(world: &mut World) -> ActionMask {
    let Ok(stage) = Stage::capture(world) else {
        return ActionMask::default();
    };
    let mut mask = ActionMask {
        wait: true,
        ..default()
    };
    if stage.editable() {
        mask.set_line.extend(0..stage.network.unlocked);
        let free_locomotives =
            stage.vehicles.len() + stage.held.locomotives < stage.fleet.locomotives;
        let free_carriages = stage.vehicles.iter().map(|v| v.carriages).sum::<usize>()
            + stage.held.carriages
            < stage.fleet.carriages;
        let movable_lines = (0..stage.network.unlocked)
            .filter(|line| stage.placement(*line, 0).is_ok())
            .collect::<Vec<_>>();
        for line in 0..stage.network.unlocked {
            let count = stage.vehicles.iter().filter(|v| v.line == line).count();
            if free_locomotives
                && stage.load_allows(line, None)
                && stage.placement(line, count).is_ok()
            {
                mask.deploy_train.push(line);
            }
            if stage.mode != GameMode::Extreme
                && stage
                    .vehicles
                    .iter()
                    .any(|v| v.line == line && !v.retiring && v.pending.is_none())
            {
                mask.recall_train.push(line);
            }
            if free_carriages
                && stage
                    .vehicles
                    .iter()
                    .any(|v| v.line == line && stage.can_attach(v))
            {
                mask.attach_carriage.push(line);
            }
        }
        if stage.mode != GameMode::Extreme {
            for train in stage
                .vehicles
                .iter()
                .filter(|v| !v.retiring && v.pending.is_none())
            {
                let lines = movable_lines
                    .iter()
                    .copied()
                    .filter(|line| stage.load_allows(*line, Some(train)))
                    .collect::<Vec<_>>();
                if !lines.is_empty() {
                    mask.move_train.push(TrainMoveMask {
                        train: train.id.0,
                        lines,
                    });
                }
                let targets = stage
                    .vehicles
                    .iter()
                    .filter(|target| target.id != train.id && stage.can_attach(target))
                    .map(|target| target.id.0)
                    .collect::<Vec<_>>();
                if !targets.is_empty() {
                    for index in 1..=train.carriages {
                        mask.move_carriage.push(CarriageMoveMask {
                            train: train.id.0,
                            index,
                            targets: targets.clone(),
                        });
                    }
                }
            }
        }
        if stage.installed.len() < stage.interchanges.total {
            mask.install_interchange = stage
                .stations
                .iter()
                .filter(|(_, entity)| !stage.installed.contains(entity))
                .map(|(id, _)| *id)
                .collect();
            mask.install_interchange.sort_unstable();
        }
    }
    if stage.state == GameState::Upgrade && !stage.defeated {
        mask.choose_upgrade = (0..2)
            .filter(|index| {
                stage
                    .clone()
                    .prepare(&GameCommand::ChooseUpgrade { index: *index })
                    .is_ok()
            })
            .collect();
    }
    mask
}

#[cfg(test)]
mod id_tests {
    use super::*;
    #[test]
    fn id_sync_observes_replacements_removals_and_allocator_restores() {
        let mut world = World::new();
        let station = world
            .spawn(Station {
                position: Vec2::ZERO,
                shape: crate::game::stations::Shape::Circle,
            })
            .id();
        sync_object_ids(&mut world);
        let initial = object_id(&world, station).unwrap();
        sync_object_ids(&mut world);
        assert!(!world.resource::<ObjectIdChanges>().0);
        world.entity_mut(station).insert(ObjectId(900));
        world.insert_resource(ObjectIds::default());
        sync_object_ids(&mut world);
        assert_eq!(world.resource_mut::<ObjectIds>().allocate().unwrap().0, 901);
        world.entity_mut(station).remove::<ObjectId>();
        sync_object_ids(&mut world);
        assert!(object_id(&world, station).unwrap() > 900);
        assert_ne!(object_id(&world, station).unwrap(), initial);
        world.insert_resource(ObjectIds::default());
        sync_object_ids(&mut world);
        assert!(world.resource_mut::<ObjectIds>().allocate().unwrap().0 > 902);
    }
}

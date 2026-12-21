//! Creative editor transactions preserve riders when stations or occupied tracks disappear.
use crate::game::{
    modes::{GameMode, ModeSelection},
    network::Network,
    passengers::{Onboard, Passenger, StationQueue},
    simulation::{RailLeg, Train},
    state::GameState,
    stations::{STATION_RADIUS, Shape, Station},
    terrain::Terrain,
};
use bevy::prelude::*;

pub const UNLIMITED: usize = usize::MAX;
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum EditorTool {
    #[default]
    Routes,
    Add,
    Reshape,
    Delete,
    Demand,
}
impl EditorTool {
    pub fn next(self) -> Self {
        match self {
            Self::Routes => Self::Add,
            Self::Add => Self::Reshape,
            Self::Reshape => Self::Delete,
            Self::Delete => Self::Demand,
            Self::Demand => Self::Routes,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Routes => "ROTAS",
            Self::Add => "ADICIONAR",
            Self::Reshape => "FORMATO",
            Self::Delete => "REMOVER",
            Self::Demand => "FLUXO",
        }
    }
}
#[derive(Resource, Clone, serde::Serialize, serde::Deserialize)]
pub struct CreativeEditor {
    pub tool: EditorTool,
    pub shape: Shape,
    pub notice: String,
    pub displaced: Vec<Passenger>,
}
impl Default for CreativeEditor {
    fn default() -> Self {
        Self {
            tool: default(),
            shape: Shape::Circle,
            notice: String::new(),
            displaced: Vec::new(),
        }
    }
}
#[derive(
    Component, Default, Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize,
)]
pub enum StationDemand {
    Quiet,
    #[default]
    Normal,
    Busy,
}
impl StationDemand {
    pub fn weight(self) -> usize {
        match self {
            Self::Quiet => 0,
            Self::Normal => 1,
            Self::Busy => 3,
        }
    }
    pub fn next(self) -> Self {
        match self {
            Self::Quiet => Self::Normal,
            Self::Normal => Self::Busy,
            Self::Busy => Self::Quiet,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Quiet => "sem partidas",
            Self::Normal => "fluxo normal",
            Self::Busy => "fluxo intenso",
        }
    }
}
pub fn shape_name(shape: Shape) -> &'static str {
    match shape {
        Shape::Circle => "CÍRCULO",
        Shape::Triangle => "TRIÂNGULO",
        Shape::Square => "QUADRADO",
        Shape::Diamond => "LOSANGO",
        Shape::Pentagon => "PENTÁGONO",
        Shape::Star => "ESTRELA",
        Shape::Cross => "CRUZ",
        Shape::Wedge => "SETOR",
        Shape::Egg => "OVAL",
        Shape::Gem => "GEMA",
    }
}
#[derive(Message, Clone, Copy, Debug)]
pub enum CreativeCommand {
    Add { position: Vec2, shape: Shape },
    Reshape { station: Entity, shape: Shape },
    Delete(Entity),
    CycleDemand(Entity),
}
pub struct CreativePlugin;
impl Plugin for CreativePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<CreativeEditor>()
            .add_message::<CreativeCommand>()
            .init_resource::<Requests>()
            .add_systems(
                Update,
                apply.in_set(super::schedule::GameSet::EditingCommands),
            );
    }
}
#[derive(Resource, Default)]
struct Requests(bevy::ecs::message::MessageCursor<CreativeCommand>);
fn apply(world: &mut World) {
    if world.resource::<Messages<CreativeCommand>>().is_empty() {
        return;
    }
    let requests = world.resource_scope(|world, mut cursor: Mut<Requests>| {
        cursor
            .0
            .read(world.resource::<Messages<CreativeCommand>>())
            .copied()
            .collect::<Vec<_>>()
    });
    if world.resource::<ModeSelection>().active != GameMode::Creative
        || !matches!(
            crate::game::state::command_state(
                world.resource::<State<GameState>>(),
                world.resource::<NextState<GameState>>(),
            ),
            GameState::Playing | GameState::Paused
        )
        || world
            .resource::<crate::game::progression::WeeklyProgress>()
            .offers
            .is_some()
    {
        return;
    }
    for request in requests {
        let notice = match request {
            CreativeCommand::Add { position, shape } => {
                if !position.is_finite()
                    || position.x.abs() > 460.
                    || position.y.abs() > 235.
                    || !world
                        .resource::<Terrain>()
                        .is_land(position, STATION_RADIUS + 8.)
                    || world
                        .query::<&Station>()
                        .iter(world)
                        .any(|station| station.position.distance(position) < 55.)
                {
                    "Escolha um ponto em terra, afastado das outras estações".to_owned()
                } else {
                    let passengers =
                        std::mem::take(&mut world.resource_mut::<CreativeEditor>().displaced);
                    let rules = world
                        .get_resource::<crate::game::maps::MapSelection>()
                        .map_or(crate::game::maps::CityMap::Procedural, |maps| maps.active)
                        .rules();
                    world.spawn((
                        Station { shape, position },
                        StationQueue {
                            passengers: passengers.into(),
                            capacity: rules.station_capacity,
                            ..default()
                        },
                    ));
                    "Estação adicionada".to_owned()
                }
            }
            CreativeCommand::Reshape { station, shape } => {
                if let Some(mut station) = world.get_mut::<Station>(station) {
                    station.shape = shape;
                    "Formato atualizado; filas e conexões preservadas".to_owned()
                } else {
                    continue;
                }
            }
            CreativeCommand::CycleDemand(station) => {
                if world.get::<Station>(station).is_none() {
                    continue;
                }
                let level = world
                    .get::<StationDemand>(station)
                    .copied()
                    .unwrap_or_default()
                    .next();
                world.entity_mut(station).insert(level);
                format!("Estação: {}", level.name())
            }
            CreativeCommand::Delete(station) => {
                if world.get::<Station>(station).is_none() {
                    continue;
                }
                delete_station(world, station);
                "Estação removida; passageiros preservados na estação mais próxima ou aguardando reposição".to_owned()
            }
        };
        world.resource_mut::<CreativeEditor>().notice = notice;
    }
}
pub(crate) fn delete_station(world: &mut World, station: Entity) {
    let position = world.get::<Station>(station).unwrap().position;
    let target = world
        .query::<(Entity, &Station)>()
        .iter(world)
        .filter(|(entity, _)| *entity != station)
        .min_by(|(a, sa), (b, sb)| {
            sa.position
                .distance_squared(position)
                .total_cmp(&sb.position.distance_squared(position))
                .then_with(|| a.to_bits().cmp(&b.to_bits()))
        })
        .map(|(entity, _)| entity);
    let affected = world
        .query::<(Entity, &Train, &RailLeg)>()
        .iter(world)
        .filter(|(_, _, leg)| leg.from == station || leg.to == station)
        .map(|(entity, train, _)| (entity, train.line, train.track_revision))
        .collect::<Vec<_>>();
    let mut passengers = world
        .get::<StationQueue>(station)
        .unwrap()
        .settled_passengers()
        .collect::<Vec<_>>();
    for (entity, line, generation) in affected {
        passengers.extend_from_slice(&world.get::<Onboard>(entity).unwrap().passengers);
        let mut fleet = world.resource_mut::<crate::game::fleet::Fleet>();
        if fleet
            .serviced
            .get(&line)
            .is_some_and(|created| *created <= generation)
        {
            fleet.serviced.remove(&line);
        }
        world.despawn(entity);
    }
    if let Some(target) = target {
        world
            .get_mut::<StationQueue>(target)
            .unwrap()
            .passengers
            .extend(passengers);
    } else {
        world
            .resource_mut::<CreativeEditor>()
            .displaced
            .extend(passengers);
    }
    let mut network = world.resource_mut::<Network>();
    for i in 0..network.lines.len() {
        if network.lines[i].stops.contains(&station) {
            let mut line = network.lines[i].clone();
            line.stops.retain(|stop| *stop != station);
            if line.stops.len() < 2 {
                line = default();
            } else if line.stops.len() < 3 {
                line.closed = false;
            }
            network.install_line(i, line);
        }
    }
    world.despawn(station);
}

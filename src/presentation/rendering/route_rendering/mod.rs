//! Route meshes, occupied historical tracks and independent station hover feedback.
use super::VectorAssets;
use crate::{
    game::{
        geometry::TrackPath,
        interchanges::Interchange,
        network::Network,
        simulation::{RailLeg, Train},
        stations::Station,
    },
    presentation::input::{MapTool, PointerState},
};
use bevy::{ecs::system::SystemParam, prelude::*};
use std::collections::{HashMap, HashSet};

pub(super) fn register(app: &mut App) {
    app.add_systems(
        PostUpdate,
        (draw_routes, draw_hover).before(bevy::transform::TransformSystems::Propagate),
    );
}

#[derive(Component)]
struct RouteVisual;

#[derive(Component)]
struct HoverVisual;

#[derive(Default, PartialEq)]
struct HoverPreview {
    position: Option<Vec2>,
    tool: MapTool,
    line: usize,
}

/// Only a live route gesture makes cursor position relevant to the rails.
#[derive(Default, PartialEq)]
struct RoutePreview {
    draft: Option<crate::game::network::Draft>,
    position: Option<Vec2>,
    hovered: Option<Entity>,
    error: Option<crate::game::terrain::TunnelError>,
    highlight_line: bool,
}
impl From<&PointerState> for RoutePreview {
    fn from(pointer: &PointerState) -> Self {
        let editing = pointer.draft.is_some();
        Self {
            draft: pointer.draft.clone(),
            position: pointer.position.filter(|_| editing),
            hovered: pointer.hovered.filter(|_| editing),
            error: pointer.error.filter(|_| editing),
            highlight_line: pointer.highlight_line,
        }
    }
}
#[derive(Clone, Hash, PartialEq, Eq)]
struct VisualKey {
    kind: u8,
    material: AssetId<ColorMaterial>,
    geometry: Vec<u32>,
}
impl VisualKey {
    fn path(
        kind: u8,
        material: &Handle<ColorMaterial>,
        path: &TrackPath,
        obstacles: &[Vec2],
    ) -> Self {
        Self {
            kind,
            material: material.id(),
            geometry: std::iter::once(path.points().len() as u32)
                .chain(
                    path.points()
                        .iter()
                        .chain(obstacles)
                        .flat_map(|p| [p.x.to_bits(), p.y.to_bits()]),
                )
                .collect(),
        }
    }
    fn marker(kind: u8, material: &Handle<ColorMaterial>, position: Vec2, scale: Vec2) -> Self {
        Self {
            kind,
            material: material.id(),
            geometry: vec![
                position.x.to_bits(),
                position.y.to_bits(),
                scale.x.to_bits(),
                scale.y.to_bits(),
            ],
        }
    }
}
#[derive(Default)]
struct RouteCache {
    entities: HashMap<VisualKey, Entity>,
    used: HashSet<VisualKey>,
}
impl RouteCache {
    fn draw(
        &mut self,
        commands: &mut Commands,
        present: &Query<Entity, With<RouteVisual>>,
        key: VisualKey,
        spawn: impl FnOnce(&mut Commands) -> Entity,
    ) {
        if self.used.contains(&key) {
            return;
        }
        self.used.insert(key.clone());
        if self
            .entities
            .get(&key)
            .is_some_and(|entity| present.contains(*entity))
        {
            return;
        }
        self.entities.insert(key, spawn(commands));
    }
    fn finish(&mut self, commands: &mut Commands) {
        self.entities.retain(|key, entity| {
            if self.used.contains(key) {
                true
            } else {
                commands.entity(*entity).try_despawn();
                false
            }
        });
    }
}

#[derive(SystemParam)]
struct RouteHistory<'w, 's> {
    visuals: Query<'w, 's, Entity, With<RouteVisual>>,
    preview: Local<'s, RoutePreview>,
    cache: Local<'s, RouteCache>,
    removed_legs: RemovedComponents<'w, 's, RailLeg>,
}

fn dot(
    commands: &mut Commands,
    assets: &VectorAssets,
    p: Vec2,
    radius: f32,
    material: &Handle<ColorMaterial>,
    z: f32,
) {
    commands.spawn((
        HoverVisual,
        bevy::camera::visibility::RenderLayers::layer(1),
        Mesh2d(assets.circle.clone()),
        MeshMaterial2d(material.clone()),
        Transform::from_translation(p.extend(z)).with_scale(Vec3::new(radius, radius, 1.0)),
    ));
}

fn segment(
    commands: &mut Commands,
    cache: &mut RouteCache,
    present: &Query<Entity, With<RouteVisual>>,
    meshes: &mut Assets<Mesh>,
    path: &TrackPath,
    material: &Handle<ColorMaterial>,
) {
    cache.draw(
        commands,
        present,
        VisualKey::path(0, material, path, &[]),
        |commands| {
            commands
                .spawn((
                    RouteVisual,
                    Mesh2d(meshes.add(crate::presentation::rail_mesh::stroke(path, false))),
                    MeshMaterial2d(material.clone()),
                    Transform::from_xyz(0., 0., 1.),
                ))
                .id()
        },
    );
}
fn dashed_segment(
    commands: &mut Commands,
    cache: &mut RouteCache,
    present: &Query<Entity, With<RouteVisual>>,
    assets: &VectorAssets,
    meshes: &mut Assets<Mesh>,
    path: &TrackPath,
) {
    if path.length() < 0.001 {
        return;
    }
    cache.draw(
        commands,
        present,
        VisualKey::path(1, &assets.invalid, path, &[]),
        |commands| {
            commands
                .spawn((
                    RouteVisual,
                    Mesh2d(meshes.add(crate::presentation::rail_mesh::stroke(path, true))),
                    MeshMaterial2d(assets.invalid.clone()),
                    Transform::from_xyz(0., 0., 2.5),
                ))
                .id()
        },
    );
}

fn terminal_bar(
    commands: &mut Commands,
    cache: &mut RouteCache,
    present: &Query<Entity, With<RouteVisual>>,
    assets: &VectorAssets,
    tip: Vec2,
    across: Vec2,
    material: &Handle<ColorMaterial>,
) {
    cache.draw(
        commands,
        present,
        VisualKey::marker(2, material, tip, across),
        |commands| {
            commands
                .spawn((
                    RouteVisual,
                    Mesh2d(assets.square.clone()),
                    MeshMaterial2d(material.clone()),
                    Transform::from_translation(tip.extend(1.))
                        .with_rotation(Quat::from_rotation_z(across.y.atan2(across.x)))
                        .with_scale(Vec3::new(crate::game::terminals::HALF_BAR, 3.5, 1.)),
                ))
                .id()
        },
    );
}
fn draw_routes(
    mut commands: Commands,
    assets: (
        Res<VectorAssets>,
        ResMut<Assets<Mesh>>,
        Query<Ref<Interchange>>,
    ),
    network: Option<Res<Network>>,
    pointer: Option<Res<PointerState>>,
    stations: Query<(Entity, Ref<Station>)>,
    mut history: RouteHistory,
    legs: Query<(&Train, Ref<RailLeg>)>,
) {
    let (assets, mut meshes, facilities) = assets;
    let (Some(network), Some(pointer)) = (network, pointer) else {
        return;
    };
    let preview = RoutePreview::from(&*pointer);
    let preview_changed = *history.preview != preview;
    *history.preview = preview;
    let removed = history.removed_legs.read().count() > 0;
    if !removed
        && !network.is_changed()
        && !preview_changed
        && !stations.iter().any(|(_, station)| station.is_changed())
        && !facilities.iter().any(|facility| facility.is_added())
        && !legs.iter().any(|(_, leg)| leg.is_changed())
    {
        return;
    }
    history.cache.used.clear();
    let mut display = (*network).clone();
    if let Some(draft) = pointer.draft.as_ref().filter(|_| pointer.error.is_none()) {
        display.lines[draft.line] = draft.route.clone();
    }
    for (index, route) in display.lines.iter().enumerate() {
        let mut stops = route.stops.clone();
        if route.closed
            && let Some(first) = stops.first().copied()
        {
            stops.push(first);
        }
        for pair in stops.windows(2) {
            if pointer.draft.as_ref().is_some_and(|draft| {
                draft.line == index
                    && pointer.error.is_none()
                    && pointer.position.is_some()
                    && draft.insertion_gap() == Some((pair[0], pair[1]))
            }) {
                continue;
            }
            if let Some(path) =
                crate::game::tracks::path_for(&display, index, pair[0], pair[1], |entity| {
                    stations
                        .get(entity)
                        .ok()
                        .map(|(_, station)| station.position)
                })
            {
                let skipped = stations
                    .iter()
                    .filter(|(entity, _)| *entity != pair[0] && *entity != pair[1])
                    .map(|(_, station)| station.position)
                    .collect::<Vec<_>>();
                history.cache.draw(
                    &mut commands,
                    &history.visuals,
                    VisualKey::path(3, &assets.lines[index], &path, &skipped),
                    |commands| {
                        commands
                            .spawn((
                                RouteVisual,
                                Mesh2d(
                                    meshes
                                        .add(crate::presentation::bypass::stroke(&path, &skipped)),
                                ),
                                MeshMaterial2d(assets.lines[index].clone()),
                                Transform::from_xyz(0., 0., 1.),
                            ))
                            .id()
                    },
                );
            }
        }
    }
    let dragging_end = pointer.draft.as_ref().filter(|draft| {
        !draft.route.closed
            && draft.insertion_gap().is_none()
            && pointer.position.is_some()
            && pointer.hovered.is_none()
    });
    for terminal in crate::game::terminals::handles(&display, |entity| {
        stations
            .get(entity)
            .ok()
            .map(|(_, station)| station.position)
    }) {
        if dragging_end.is_some_and(|draft| {
            draft.line == terminal.line && draft.endpoint() == terminal.station
        }) {
            continue;
        }
        segment(
            &mut commands,
            &mut history.cache,
            &history.visuals,
            &mut meshes,
            &TrackPath::between(terminal.center, terminal.tip),
            &assets.lines[terminal.line],
        );
        terminal_bar(
            &mut commands,
            &mut history.cache,
            &history.visuals,
            &assets,
            terminal.tip,
            terminal.across,
            &assets.lines[terminal.line],
        );
    }
    // Retain the occupied track until a train finishes its leg after an edit.
    for (train, leg) in &legs {
        let draft = pointer
            .draft
            .as_ref()
            .filter(|draft| draft.line == train.line && pointer.error.is_none());
        let line = &display.lines[train.line];
        let bending_occupied = draft
            .and_then(|draft| draft.insertion_gap())
            .is_some_and(|(a, b)| (a == leg.from && b == leg.to) || (a == leg.to && b == leg.from));
        let current =
            crate::game::tracks::path_for(&display, train.line, leg.from, leg.to, |entity| {
                stations
                    .get(entity)
                    .ok()
                    .map(|(_, station)| station.position)
            });
        let changed = current.is_none_or(|path| path.points() != leg.path.points());
        if !crate::game::tracks::connects(line, leg.from, leg.to) || bending_occupied || changed {
            segment(
                &mut commands,
                &mut history.cache,
                &history.visuals,
                &mut meshes,
                &leg.path,
                &assets.lines[train.line],
            );
        }
    }
    if pointer.error.is_some()
        && let Some(draft) = &pointer.draft
    {
        let mut stops = draft.route.stops.clone();
        if draft.route.closed
            && let Some(first) = stops.first().copied()
        {
            stops.push(first);
        }
        let mut candidate = (*network).clone();
        candidate.lines[draft.line] = draft.route.clone();
        for pair in stops.windows(2) {
            if let Some(path) =
                crate::game::tracks::path_for(&candidate, draft.line, pair[0], pair[1], |entity| {
                    stations
                        .get(entity)
                        .ok()
                        .map(|(_, station)| station.position)
                })
            {
                dashed_segment(
                    &mut commands,
                    &mut history.cache,
                    &history.visuals,
                    &assets,
                    &mut meshes,
                    &path,
                );
            }
        }
    }
    if let (Some(draft), Some(p)) = (&pointer.draft, pointer.position) {
        let positions = if let Some((from, to)) = draft.insertion_gap() {
            match (stations.get(from), stations.get(to)) {
                (Ok((_, a)), Ok((_, b))) => vec![(a.position, p), (p, b.position)],
                _ => Vec::new(),
            }
        } else if !draft.route.closed {
            stations
                .get(draft.endpoint())
                .map(|(_, station)| vec![(station.position, p)])
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        for (a, b) in positions {
            let path = TrackPath::between(a, b);
            if dragging_end.is_some()
                && let Some((tip, across)) = crate::game::terminals::preview(&path)
            {
                let material = if pointer.error.is_some() {
                    &assets.invalid
                } else {
                    &assets.lines[draft.line]
                };
                terminal_bar(
                    &mut commands,
                    &mut history.cache,
                    &history.visuals,
                    &assets,
                    tip,
                    across,
                    material,
                );
            }
            if pointer.error.is_some() {
                dashed_segment(
                    &mut commands,
                    &mut history.cache,
                    &history.visuals,
                    &assets,
                    &mut meshes,
                    &path,
                );
            } else {
                segment(
                    &mut commands,
                    &mut history.cache,
                    &history.visuals,
                    &mut meshes,
                    &path,
                    &assets.lines[draft.line],
                );
            }
        }
    }
    let highlighted = pointer
        .draft
        .as_ref()
        .map(|draft| draft.line)
        .or_else(|| pointer.highlight_line.then_some(network.selected));
    if let Some(index) = highlighted {
        for entity in &display.lines[index].stops {
            if let Ok((_, station)) = stations.get(*entity) {
                history.cache.draw(
                    &mut commands,
                    &history.visuals,
                    VisualKey::marker(
                        4,
                        &assets.lines[index],
                        station.position,
                        Vec2::splat(if facilities.contains(*entity) {
                            1.5
                        } else {
                            1.
                        }),
                    ),
                    |commands| {
                        commands
                            .spawn((
                                RouteVisual,
                                bevy::camera::visibility::RenderLayers::layer(1),
                                Mesh2d(assets.connection_ring.clone()),
                                MeshMaterial2d(assets.lines[index].clone()),
                                Transform::from_translation(station.position.extend(2.8))
                                    .with_scale(Vec3::splat(if facilities.contains(*entity) {
                                        1.5
                                    } else {
                                        1.
                                    })),
                            ))
                            .id()
                    },
                );
            }
        }
    }
    history.cache.finish(&mut commands);
}

/// Hover rings use shared assets and never invalidate the track meshes.
fn draw_hover(
    mut commands: Commands,
    assets: Res<VectorAssets>,
    pointer: Res<PointerState>,
    network: Res<Network>,
    stations: Query<&Station>,
    previous: Query<Entity, With<HoverVisual>>,
    mut last: Local<HoverPreview>,
) {
    let preview = HoverPreview {
        position: pointer
            .hovered
            .and_then(|entity| stations.get(entity).ok().map(|station| station.position)),
        tool: pointer.tool,
        line: network.selected,
    };
    if *last == preview {
        return;
    }
    for entity in &previous {
        commands.entity(entity).despawn();
    }
    *last = preview;
    if let Some(position) = last.position {
        dot(
            &mut commands,
            &assets,
            position,
            if pointer.tool == crate::presentation::input::MapTool::Interchange {
                33.0
            } else {
                21.0
            },
            if pointer.tool == crate::presentation::input::MapTool::Interchange {
                &assets.lines[3]
            } else {
                &assets.lines[network.selected]
            },
            3.0,
        );
        dot(
            &mut commands,
            &assets,
            position,
            if pointer.tool == crate::presentation::input::MapTool::Interchange {
                30.0
            } else {
                18.0
            },
            &assets.background,
            3.1,
        );
    }
}

#[cfg(test)]
mod tests;

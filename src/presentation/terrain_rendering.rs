//! Water ribbons and tunnel portals, rendered from the collision geometry.
use crate::game::{
    network::Network,
    terrain::{RouteEnvironment, Terrain},
};
use crate::presentation::appearance::{ThemeMaterials, ThemeRole};
use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};

#[derive(Resource)]
struct TerrainAssets {
    bar: Handle<Mesh>,
    portal: Handle<ColorMaterial>,
    cut: Handle<ColorMaterial>,
}
#[derive(Component)]
struct PortalVisual;
type PortalKey = (usize, u64, u64, Vec<(u32, u32)>);
#[derive(Component)]
struct RiverVisual;
pub struct TerrainRenderingPlugin;
impl Plugin for TerrainRenderingPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<crate::game::maps::MapSelection>()
            .init_resource::<ThemeMaterials>()
            .add_systems(Startup, setup_terrain)
            .add_systems(
                PostUpdate,
                (refresh_river, draw_portals).before(bevy::transform::TransformSystems::Propagate),
            );
    }
}
fn setup_terrain(
    mut commands: Commands,
    terrain: Res<Terrain>,
    maps: Res<crate::game::maps::MapSelection>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    mut theme: ResMut<ThemeMaterials>,
) {
    commands.insert_resource(TerrainAssets {
        bar: meshes.add(Rectangle::new(2.5, 13.0)),
        cut: theme.add(&mut materials, ThemeRole::MapBackground, 1.),
        portal: theme.add(&mut materials, ThemeRole::Portal, 1.),
    });
    spawn_river(
        &mut commands,
        &terrain,
        maps.active,
        &mut meshes,
        &mut materials,
        &mut theme,
    );
}
fn refresh_river(
    mut commands: Commands,
    terrain: Res<Terrain>,
    maps: Res<crate::game::maps::MapSelection>,
    old: Query<Entity, With<RiverVisual>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    mut theme: ResMut<ThemeMaterials>,
) {
    if !terrain.is_changed() && !maps.is_changed() {
        return;
    }
    for entity in &old {
        commands.entity(entity).despawn();
    }
    spawn_river(
        &mut commands,
        &terrain,
        maps.active,
        &mut meshes,
        &mut materials,
        &mut theme,
    );
}
fn spawn_river(
    commands: &mut Commands,
    terrain: &Terrain,
    city: crate::game::maps::CityMap,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<ColorMaterial>,
    theme: &mut ThemeMaterials,
) {
    let Some(river) = &terrain.river else {
        return;
    };
    let (_water, outline) = crate::presentation::palette::water(city);
    if outline.is_some() {
        let mut positions = Vec::new();
        let mut indices = Vec::new();
        for (a, b) in river.banks() {
            let normal = (b - a).normalize_or_zero().perp() * 1.5;
            let start = positions.len() as u32;
            positions
                .extend([a - normal, a + normal, b - normal, b + normal].map(|p| [p.x, p.y, 0.]));
            indices.extend([start, start + 2, start + 1, start + 1, start + 2, start + 3]);
            // Round endpoint coverage seals the small wedges between adjacent
            // bank segments, including the dense sampled corners of the Thames.
            for point in [a, b] {
                let center = positions.len() as u32;
                positions.push([point.x, point.y, 0.]);
                for step in 0..12 {
                    let p =
                        point + Vec2::from_angle(step as f32 * std::f32::consts::TAU / 12.) * 1.5;
                    positions.push([p.x, p.y, 0.]);
                }
                for step in 0..12 {
                    indices.extend([center, center + step + 1, center + (step + 1) % 12 + 1]);
                }
            }
        }
        let count = positions.len();
        let mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0., 0., 1.]; count])
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, vec![[0., 0.]; count])
        .with_inserted_indices(Indices::U32(indices));
        commands.spawn((
            RiverVisual,
            Mesh2d(meshes.add(mesh)),
            MeshMaterial2d(theme.add_for_city(materials, ThemeRole::Shore, 1., Some(city))),
            Transform::from_xyz(0., 0., -3.9),
        ));
    }
    let mut positions = Vec::with_capacity(river.centers.len() * 2);
    let mut indices = Vec::new();
    for i in 0..river.centers.len() {
        let [a, b] = river.section(i);
        positions.push([a.x, a.y, 0.]);
        positions.push([b.x, b.y, 0.]);
        if i + 1 < river.centers.len() {
            let a = (i * 2) as u32;
            indices.extend_from_slice(&[a, a + 2, a + 1, a + 1, a + 2, a + 3]);
        }
    }
    let n = positions.len();
    let mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 0.0, 1.0]; n])
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, vec![[0.0, 0.0]; n])
    .with_inserted_indices(Indices::U32(indices));
    for island in &river.islands {
        let area: f32 = island.banks().map(|(a, b)| a.perp_dot(b)).sum();
        let vertices = island
            .outline
            .iter()
            .map(|point| [point.x, point.y, 0.])
            .collect::<Vec<_>>();
        let mut indices = Vec::new();
        for index in 1..vertices.len().saturating_sub(1) {
            if area >= 0. {
                indices.extend([0, index as u32, index as u32 + 1]);
            } else {
                indices.extend([0, index as u32 + 1, index as u32]);
            }
        }
        let count = vertices.len();
        let mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, vertices)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0., 0., 1.]; count])
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, vec![[0., 0.]; count])
        .with_inserted_indices(Indices::U32(indices));
        commands.spawn((
            RiverVisual,
            Mesh2d(meshes.add(mesh)),
            MeshMaterial2d(theme.add(materials, ThemeRole::MapBackground, 1.)),
            Transform::from_xyz(0., 0., -4.),
        ));
    }
    commands.spawn((
        RiverVisual,
        Mesh2d(meshes.add(mesh)),
        MeshMaterial2d(theme.add_for_city(materials, ThemeRole::Water, 1., Some(city))),
        Transform::from_xyz(0.0, 0.0, -5.0),
    ));
}
fn draw_portals(
    mut commands: Commands,
    environment: RouteEnvironment,
    network: Res<Network>,
    assets: Res<TerrainAssets>,
    old: Query<Entity, With<PortalVisual>>,
    mut previous: Local<Vec<PortalKey>>,
    mut removed: RemovedComponents<crate::game::simulation::RailLeg>,
) {
    let removed = removed.read().count() > 0;
    if !removed
        && !network.is_changed()
        && !environment.terrain.is_changed()
        && !environment.legs.iter().any(|(_, leg)| leg.is_changed())
    {
        return;
    }
    let allocated = environment.crossings(&network);
    let mut keys = allocated
        .iter()
        .map(|(key, path)| {
            (
                key.line,
                key.a.to_bits(),
                key.b.to_bits(),
                path.points()
                    .iter()
                    .map(|point| (point.x.to_bits(), point.y.to_bits()))
                    .collect(),
            )
        })
        .collect::<Vec<_>>();
    keys.sort_unstable();
    if *previous == keys && !environment.terrain.is_changed() {
        return;
    }
    *previous = keys;
    for e in &old {
        commands.entity(e).despawn();
    }
    let Some(river) = &environment.terrain.river else {
        return;
    };
    for (_, path) in &allocated {
        let mut cuts = vec![0.];
        cuts.extend(river.shore_crossings(path));
        cuts.push(path.length());
        for interval in cuts.windows(2) {
            if !river.contains(path.sample((interval[0] + interval[1]) * 0.5).0) {
                continue;
            }
            let mut distance = interval[0] + 3.;
            while distance + 1.25 < interval[1] {
                let (p, angle) = path.sample(distance);
                commands.spawn((
                    PortalVisual,
                    Mesh2d(assets.bar.clone()),
                    MeshMaterial2d(assets.cut.clone()),
                    Transform::from_translation(p.extend(2.1))
                        .with_rotation(Quat::from_rotation_z(angle))
                        .with_scale(Vec3::new(1., 7. / 13., 1.)),
                ));
                distance += 7.;
            }
        }
        for distance in river.shore_crossings(path) {
            let (p, angle) = path.sample(distance);
            commands.spawn((
                PortalVisual,
                Mesh2d(assets.bar.clone()),
                MeshMaterial2d(assets.portal.clone()),
                Transform::from_translation(p.extend(2.0))
                    .with_rotation(Quat::from_rotation_z(angle)),
            ));
        }
    }
}

//! Menu city thumbnails clipped from the same terrain used by the simulation.
use super::*;
use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
};
#[derive(Component)]
pub(super) struct Slide {
    elapsed: f32,
    direction: f32,
}
pub(super) fn animate(
    time: Res<Time<Real>>,
    mut commands: Commands,
    mut cards: Query<(Entity, &mut Slide, &mut Transform)>,
    preferences: Option<Res<crate::application::settings::UserPreferences>>,
) {
    for (entity, mut slide, mut transform) in &mut cards {
        if preferences.as_ref().is_some_and(|p| p.reduced_motion) {
            commands.entity(entity).remove::<Slide>();
            continue;
        }
        slide.elapsed = (slide.elapsed + time.delta_secs()).min(0.25);
        transform.translation.x +=
            slide.direction * 24. * transform.scale.x * (1. - slide.elapsed / 0.25).powi(3);
        if slide.elapsed >= 0.25 {
            commands.entity(entity).remove::<Slide>();
        }
    }
}
pub(super) struct Preview {
    water: Handle<Mesh>,
    land: Option<Handle<Mesh>>,
    shore: Option<Handle<Mesh>>,
    water_color: Handle<ColorMaterial>,
    shore_color: Handle<ColorMaterial>,
    pub colors: [Handle<ColorMaterial>; 7],
}
fn clipped(mut polygon: Vec<Vec2>) -> Vec<Vec2> {
    for (axis, limit, sign) in [
        (0, 600., 1.),
        (0, -600., -1.),
        (1, 400., 1.),
        (1, -400., -1.),
    ] {
        let input = std::mem::take(&mut polygon);
        if input.is_empty() {
            break;
        }
        let mut a = *input.last().unwrap();
        for b in input {
            let inside_a = (a[axis] - limit) * sign <= 0.;
            let inside_b = (b[axis] - limit) * sign <= 0.;
            if inside_a != inside_b {
                let t = (limit - a[axis]) / (b[axis] - a[axis]);
                polygon.push(a.lerp(b, t));
            }
            if inside_b {
                polygon.push(b);
            }
            a = b;
        }
    }
    polygon
}
fn mesh(polygons: impl IntoIterator<Item = Vec<Vec2>>) -> Mesh {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for polygon in polygons {
        let polygon = clipped(polygon);
        let first = vertices.len() as u32;
        vertices.extend(polygon.iter().map(|p| [p.x * 0.17, p.y * 0.17, 0.]));
        for index in 1..polygon.len().saturating_sub(1) {
            indices.extend([first, first + index as u32, first + index as u32 + 1]);
        }
    }
    let count = vertices.len();
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, vertices)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0., 0., 1.]; count])
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, vec![[0., 0.]; count])
    .with_inserted_indices(Indices::U32(indices))
}
pub(super) fn assets(
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<ColorMaterial>,
    registry: &mut crate::presentation::palette::LineMaterials,
    theme: &mut ThemeMaterials,
) -> [Preview; crate::game::maps::CityMap::COUNT] {
    crate::game::maps::CityMap::ALL.map(|city| {
        let terrain = city.terrain();
        let river = terrain.river.unwrap();
        let water = mesh(
            (0..river.centers.len().saturating_sub(1)).flat_map(|index| {
                let [a, b] = river.section(index);
                let [c, d] = river.section(index + 1);
                [vec![a, c, b], vec![b, c, d]]
            }),
        );
        let land = mesh(river.islands.iter().map(|island| island.outline.clone()));
        let (_fill, outline) = crate::presentation::palette::water(city);
        let shore = mesh(river.banks().filter(|_| outline.is_some()).map(|(a, b)| {
            let n = (b - a).normalize_or_zero().perp() * 3.5;
            vec![a - n, b - n, b + n, a + n]
        }));
        Preview {
            water: meshes.add(water),
            land: (!river.islands.is_empty()).then(|| meshes.add(land)),
            shore: outline.map(|_| meshes.add(shore)),
            water_color: theme.add_for_city(materials, ThemeRole::Water, 1., Some(city)),
            shore_color: theme.add_for_city(materials, ThemeRole::Shore, 1., Some(city)),
            colors: crate::presentation::palette::city_materials(materials, registry, city),
        }
    })
}
pub(super) fn draw(
    parent: &mut ChildSpawnerCommands,
    assets: &UiAssets,
    city: crate::game::maps::CityMap,
    direction: f32,
) {
    let preview = &assets.previews[crate::game::maps::CityMap::ALL
        .iter()
        .position(|candidate| *candidate == city)
        .unwrap()];
    let card = parent
        .spawn((
            LayoutAnchor::Fixed(Vec2::new(330., 30.)),
            Transform::from_xyz(330., 30., 45.),
            Visibility::default(),
        ))
        .with_children(|p| {
            p.spawn((
                Mesh2d(assets.square.clone()),
                MeshMaterial2d(assets.hover.clone()),
                Transform::from_scale(Vec3::new(240., 350., 1.)),
            ));
            p.spawn((
                Mesh2d(assets.square.clone()),
                MeshMaterial2d(assets.background.clone()),
                Transform::from_xyz(0., 0., 0.1).with_scale(Vec3::new(204., 136., 1.)),
            ));
            p.spawn((
                Mesh2d(preview.water.clone()),
                MeshMaterial2d(preview.water_color.clone()),
                Transform::from_xyz(0., 0., 0.2),
            ));
            if let Some(shore) = &preview.shore {
                p.spawn((
                    Mesh2d(shore.clone()),
                    MeshMaterial2d(preview.shore_color.clone()),
                    Transform::from_xyz(0., 0., 0.4),
                ));
            }
            if let Some(land) = &preview.land {
                p.spawn((
                    Mesh2d(land.clone()),
                    MeshMaterial2d(assets.background.clone()),
                    Transform::from_xyz(0., 0., 0.3),
                ));
            }
            let count = city.rules().maximum_lines;
            for (index, color) in preview.colors.iter().enumerate().take(count) {
                p.spawn((
                    Mesh2d(assets.circle.clone()),
                    MeshMaterial2d(color.clone()),
                    Transform::from_xyz((index as f32 - (count - 1) as f32 / 2.) * 26., -95., 1.)
                        .with_scale(Vec3::new(8., 8., 1.)),
                ));
            }
        })
        .id();
    for (x, text, action) in [
        (196., "<", SessionAction::PreviousMap),
        (464., ">", SessionAction::NextMap),
    ] {
        button(
            parent,
            assets,
            text,
            action,
            LayoutAnchor::Fixed(Vec2::new(x, 30.)),
            Vec2::new(24., 40.),
        );
    }
    let country = label(
        parent,
        city.country(),
        14.,
        MUTED,
        LayoutAnchor::Fixed(Vec2::new(330., 175.)),
    );
    let name = label(
        parent,
        city.name(),
        18.,
        INK,
        LayoutAnchor::Fixed(Vec2::new(330., 145.)),
    );
    let caption = label(
        parent,
        "PRÉVIA DA CIDADE",
        12.,
        MUTED,
        LayoutAnchor::Fixed(Vec2::new(330., -105.)),
    );
    if direction != 0. {
        for entity in [card, country, name, caption] {
            parent.commands().entity(entity).insert(Slide {
                elapsed: 0.,
                direction,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn offscreen_terrain_is_clipped_to_the_preview_rectangle() {
        let inside = vec![Vec2::ZERO, Vec2::new(50., 0.), Vec2::new(0., 50.)];
        assert_eq!(clipped(inside.clone()), inside);
        assert!(
            clipped(vec![
                Vec2::new(700., 0.),
                Vec2::new(800., 30.),
                Vec2::new(900., 0.)
            ])
            .is_empty()
        );
        let spanning = clipped(vec![
            Vec2::new(-10000., -10000.),
            Vec2::new(10000., -10000.),
            Vec2::new(0., 10000.),
        ]);
        assert!(spanning.len() >= 4);
        assert!(
            spanning.iter().all(|point| point.is_finite()
                && point.x.abs() <= 600.01
                && point.y.abs() <= 400.01)
        );
    }
}

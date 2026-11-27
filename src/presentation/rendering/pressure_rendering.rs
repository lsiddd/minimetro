//! Clockwise overload sectors behind station icons, plus station reveal animations.
use super::VectorAssets;
use crate::game::{state::Overcrowding, stations::Station};
use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};

#[derive(Component)]
pub(super) struct PressureVisual {
    station: Entity,
    mesh: Handle<Mesh>,
}
#[derive(Component, Default)]
pub(super) struct StationReveal {
    elapsed: f32,
}

fn ring(fraction: f32) -> Mesh {
    let fraction = fraction.clamp(0., 1.);
    let steps = (fraction * 64.0).ceil().max(1.0) as usize;
    let mut positions = Vec::with_capacity((steps + 1) * 2);
    let mut indices = Vec::with_capacity(steps * 6);
    for i in 0..=steps {
        let angle = std::f32::consts::FRAC_PI_2
            - fraction * std::f32::consts::TAU * i as f32 / steps as f32;
        for radius in [0.0, 22.0] {
            positions.push([radius * angle.cos(), radius * angle.sin(), 0.0]);
        }
        if i < steps {
            let a = (i * 2) as u32;
            indices.extend_from_slice(&[a, a + 3, a + 1, a, a + 2, a + 3]);
        }
    }
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(
        Mesh::ATTRIBUTE_NORMAL,
        vec![[0.0, 0.0, 1.0]; (steps + 1) * 2],
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, vec![[0.0, 0.0]; (steps + 1) * 2])
    .with_inserted_indices(Indices::U32(indices))
}

pub(super) fn add_rings(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    assets: Res<VectorAssets>,
    stations: Query<Entity, Added<Station>>,
) {
    for station in &stations {
        let mesh = meshes.add(ring(0.0));
        commands.entity(station).with_children(|p| {
            p.spawn((
                PressureVisual {
                    station,
                    mesh: mesh.clone(),
                },
                Mesh2d(mesh),
                MeshMaterial2d(assets.pressure.clone()),
                Transform::from_xyz(0.0, 0.0, -0.5),
                Visibility::Hidden,
            ));
        });
    }
}
pub(super) fn animate_pressure(
    time: Res<Time<Real>>,
    mut meshes: ResMut<Assets<Mesh>>,
    stations: Query<(
        Ref<Overcrowding>,
        Option<Ref<crate::game::interchanges::Interchange>>,
    )>,
    mut rings: Query<(Ref<PressureVisual>, &mut Visibility, &mut Transform)>,
    preferences: Option<Res<crate::application::settings::UserPreferences>>,
) {
    for (ring_visual, mut visibility, mut transform) in &mut rings {
        let Ok((pressure, facility)) = stations.get(ring_visual.station) else {
            continue;
        };
        if ring_visual.is_added()
            || pressure.is_changed()
            || facility.as_ref().is_some_and(|i| i.is_added())
        {
            if let Some(mut mesh) = meshes.get_mut(&ring_visual.mesh) {
                *mesh = ring(pressure.fraction());
            }
            *visibility = if pressure.seconds > 0.0 {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            };
        }
        let pulse = if pressure.fraction() > 0.5
            && !preferences.as_ref().is_some_and(|p| p.reduced_motion)
        {
            1.0 + 0.035 * (time.elapsed_secs() * 7.0).sin()
        } else {
            1.0
        };
        let radius = if facility.is_some() { 1.4 } else { 1.0 };
        transform.scale = Vec3::new(pulse * radius, pulse * radius, 1.0);
    }
}
pub(super) fn reveal_stations(
    time: Res<Time<Real>>,
    mut stations: Query<(&mut StationReveal, &mut Transform)>,
    preferences: Option<Res<crate::application::settings::UserPreferences>>,
) {
    for (mut reveal, mut transform) in &mut stations {
        if preferences.as_ref().is_some_and(|p| p.reduced_motion) {
            reveal.elapsed = 0.65;
            transform.scale = Vec3::ONE;
            continue;
        }
        if reveal.elapsed >= 0.65 {
            continue;
        }
        reveal.elapsed = (reveal.elapsed + time.delta_secs()).min(0.65);
        let t = reveal.elapsed / 0.65;
        let scale = 1.0 - (1.0 - t).powi(3);
        transform.scale = Vec3::new(scale, scale, 1.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn newly_created_ring_displays_existing_pressure_while_time_is_frozen() {
        let mut app = App::new();
        app.add_plugins(crate::test_support::minimal_plugins())
            .init_resource::<Assets<Mesh>>()
            .add_systems(Update, animate_pressure);
        let station = app.world_mut().spawn(Overcrowding { seconds: 8. }).id();
        app.update();
        let mesh = app.world_mut().resource_mut::<Assets<Mesh>>().add(ring(0.));
        let visual = app
            .world_mut()
            .spawn((
                PressureVisual {
                    station,
                    mesh: mesh.clone(),
                },
                Visibility::Hidden,
                Transform::default(),
            ))
            .id();
        app.update();
        assert_eq!(
            app.world().get::<Visibility>(visual),
            Some(&Visibility::Inherited)
        );
        assert!(
            app.world()
                .resource::<Assets<Mesh>>()
                .get(&mesh)
                .unwrap()
                .count_vertices()
                > 4
        );
    }

    #[test]
    fn station_appearance_freezes_for_a_photo_and_finishes_after_return() {
        let mut app = App::new();
        app.add_plugins((
            crate::test_support::minimal_plugins(),
            bevy::state::app::StatesPlugin,
        ))
        .insert_state(crate::game::state::GameState::Playing)
        .insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_millis(90),
        ))
        .add_systems(
            Update,
            reveal_stations.run_if(crate::presentation::photo::visuals_running),
        );
        let station = app
            .world_mut()
            .spawn((StationReveal::default(), Transform::default()))
            .id();
        app.update();
        app.update();
        let scale = app.world().get::<Transform>(station).unwrap().scale;
        let elapsed = app.world().get::<StationReveal>(station).unwrap().elapsed;
        assert!(scale.x > 0. && scale.x < 1.);
        app.world_mut()
            .resource_mut::<NextState<crate::game::state::GameState>>()
            .set(crate::game::state::GameState::Photo);
        for _ in 0..5 {
            app.update();
        }
        assert_eq!(app.world().get::<Transform>(station).unwrap().scale, scale);
        assert_eq!(
            app.world().get::<StationReveal>(station).unwrap().elapsed,
            elapsed
        );
        app.world_mut()
            .resource_mut::<NextState<crate::game::state::GameState>>()
            .set(crate::game::state::GameState::Playing);
        for _ in 0..8 {
            app.update();
        }
        assert_eq!(
            app.world().get::<Transform>(station).unwrap().scale,
            Vec3::ONE
        );
    }
}

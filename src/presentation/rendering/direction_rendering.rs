//! Pause-only direction markers inherit the locomotive's actual occupied-track pose.
use super::VectorAssets;
use crate::game::{simulation::Train, state::GameState};
use bevy::prelude::*;
#[derive(Component)]
pub(super) struct DirectionMarker;
pub(super) fn draw_directions(
    mut commands: Commands,
    assets: Res<VectorAssets>,
    context: (
        Res<State<GameState>>,
        Res<crate::game::progression::WeeklyProgress>,
        Res<crate::game::state::GameResult>,
    ),
    trains: Query<(Entity, &Train)>,
    mut markers: Query<
        (
            &ChildOf,
            &mut Visibility,
            &mut MeshMaterial2d<ColorMaterial>,
        ),
        With<DirectionMarker>,
    >,
) {
    let show = *context.0.get() == GameState::Paused
        && context.1.offers.is_none()
        && context.2.station.is_none();
    for (parent, mut visible, mut material) in &mut markers {
        let Ok((_, train)) = trains.get(parent.parent()) else {
            continue;
        };
        *visible = if show {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        material.0 = assets.lines[train.line].clone();
    }
    for (entity, train) in &trains {
        if markers
            .iter()
            .any(|(parent, _, _)| parent.parent() == entity)
        {
            continue;
        }
        commands.entity(entity).with_children(|parent| {
            parent.spawn((
                DirectionMarker,
                bevy::camera::visibility::RenderLayers::layer(1),
                Mesh2d(assets.direction.clone()),
                MeshMaterial2d(assets.lines[train.line].clone()),
                Transform::from_xyz(0., 18., 2.),
                if show {
                    Visibility::Inherited
                } else {
                    Visibility::Hidden
                },
            ));
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn marker_visibility_tracks_planning_pause_and_modal_state_and_despawns_with_its_train() {
        use bevy::state::app::StatesPlugin;
        let mut app = App::new();
        app.add_plugins((
            crate::test_support::minimal_plugins(),
            StatesPlugin,
            crate::game::state::GameStatePlugin,
        ))
        .init_resource::<crate::game::progression::WeeklyProgress>()
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<ColorMaterial>>()
        .init_resource::<crate::presentation::palette::LineMaterials>()
        .init_resource::<crate::presentation::appearance::ThemeMaterials>()
        .init_resource::<Assets<Font>>()
        .add_systems(Startup, super::super::setup_assets)
        .add_systems(PostUpdate, draw_directions);
        let train = app
            .world_mut()
            .spawn((
                Train {
                    track_revision: 0,
                    line: 0,
                    distance: 50.,
                    direction: -1,
                    dwell: 0.,
                },
                Transform::default(),
                Visibility::default(),
            ))
            .id();
        app.update();
        for (state, visible) in [
            (GameState::Paused, true),
            (GameState::Playing, false),
            (GameState::Upgrade, false),
            (GameState::Menu, false),
            (GameState::GameOver, false),
            (GameState::Paused, true),
        ] {
            app.world_mut()
                .resource_mut::<NextState<GameState>>()
                .set(state);
            app.update();
            let world = app.world_mut();
            let mut query = world.query_filtered::<&Visibility, With<DirectionMarker>>();
            assert_eq!(query.iter(world).count(), 1);
            assert_eq!(
                *query.single(world).unwrap(),
                if visible {
                    Visibility::Inherited
                } else {
                    Visibility::Hidden
                }
            );
        }
        app.world_mut()
            .resource_mut::<crate::game::progression::WeeklyProgress>()
            .offers = Some([
            crate::game::progression::Upgrade::Carriage,
            crate::game::progression::Upgrade::Tunnels,
        ]);
        app.update();
        let world = app.world_mut();
        assert_eq!(
            *world
                .query_filtered::<&Visibility, With<DirectionMarker>>()
                .single(world)
                .unwrap(),
            Visibility::Hidden
        );
        world.despawn(train);
        app.update();
        let world = app.world_mut();
        assert_eq!(
            world
                .query_filtered::<Entity, With<DirectionMarker>>()
                .iter(world)
                .count(),
            0
        );
    }
}

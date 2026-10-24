//! Lightweight agent controls. Transport and planning stay outside presentation.
use crate::application::{
    agent_runtime::{AgentApplySet, AgentStatus},
    session::SessionReset,
};
use bevy::prelude::*;

pub struct AgentControlsPlugin;

impl Plugin for AgentControlsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<AgentStatus>()
            .init_resource::<crate::application::agent::PublicViewport>()
            .add_systems(Update, toggle.before(AgentApplySet))
            .add_systems(PostUpdate, public_viewport)
            .add_observer(|_: On<SessionReset>, mut status: ResMut<AgentStatus>| {
                status.decisions = 0;
                status.rejected = 0;
                status.timeouts = 0;
            });
    }
}

fn public_viewport(
    camera: Option<
        Single<(&Camera, &GlobalTransform), With<crate::presentation::scene::MapCamera>>,
    >,
    view: Res<crate::presentation::view::MapView>,
    mut viewport: ResMut<crate::application::agent::PublicViewport>,
) {
    if let Some(camera) = camera {
        let (camera, global) = *camera;
        if let Some(size) = camera.logical_viewport_size()
            && let (Ok(first), Ok(last)) = (
                camera.viewport_to_world_2d(global, Vec2::ZERO),
                camera.viewport_to_world_2d(global, size),
            )
        {
            viewport.width = (last.x - first.x).abs() / view.scale;
            viewport.height = (last.y - first.y).abs() / view.scale;
        }
    }
}

fn toggle(keys: Res<ButtonInput<KeyCode>>, mut status: ResMut<AgentStatus>) {
    if status.available && keys.just_pressed(KeyCode::KeyA) {
        status.enabled = !status.enabled;
        status.message = if status.enabled {
            "Controle devolvido ao agente"
        } else {
            "Controle manual · A reativa o agente"
        }
        .into();
    }
}

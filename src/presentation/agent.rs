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
    layout: Res<crate::presentation::layout::HudLayout>,
    view: Res<crate::presentation::view::MapView>,
    mut viewport: ResMut<crate::application::agent::PublicViewport>,
) {
    viewport.mobile = layout.mobile;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        application::{
            agent::{PublicViewport, observe_world},
            session::SessionAction,
        },
        game::{
            expansion::projection_size,
            maps::{CityMap, MapSelection},
            passengers::{Passenger, StationQueue},
            stations::{Shape, Station},
        },
        presentation::{layout::HudLayout, view::MapView},
    };

    #[test]
    fn agent_queue_visibility_tracks_the_logical_window_after_resize() {
        let mut app = crate::build_seeded_headless_app(42);
        app.init_resource::<MapView>()
            .init_resource::<HudLayout>()
            .init_resource::<PublicViewport>()
            .add_systems(PostUpdate, public_viewport);
        app.world_mut().resource_mut::<MapSelection>().selected = CityMap::London;
        app.world_mut().write_message(SessionAction::NewGame);
        app.update();
        app.update();
        let world = app.world_mut();
        let (mut station, mut queue) = world
            .query::<(&mut Station, &mut StationQueue)>()
            .iter_mut(world)
            .next()
            .unwrap();
        station.position = Vec2::ZERO;
        queue.passengers = vec![Passenger::new(Shape::Square); 32].into();
        for (size, expected) in [(Vec2::new(640., 360.), 9), (Vec2::new(1280., 800.), 19)] {
            let layout = HudLayout::from_viewport(size);
            app.insert_resource(layout);
            let projection = projection_size(size, CityMap::London);
            app.world_mut().resource_mut::<PublicViewport>().width = projection.x;
            app.world_mut().resource_mut::<PublicViewport>().height = projection.y;
            app.update();
            let station = observe_world(app.world_mut(), 0)
                .stations
                .into_iter()
                .find(|s| s.x == 0. && s.y == 0.)
                .unwrap();
            let expected = if cfg!(any(target_os = "android", target_os = "ios")) {
                9
            } else {
                expected
            };
            assert_eq!(station.queue_visible_count, expected);
            assert_eq!(station.queue.len(), expected);
        }
    }
}

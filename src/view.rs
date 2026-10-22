//! Time-driven map expansion; HUD coordinates remain independent of world scale.
use crate::{
    modes::{GameMode, ModeSelection},
    rendering::MapCamera,
    state::{DAY_SECONDS, GameClock},
};
use bevy::prelude::*;

/// The city opens over fifty-five days after an initial one-day hold.
/// These scale values are project tuning, not extracted commercial map data.
pub fn city_scale(elapsed: f32) -> f32 {
    let progress = ((elapsed / DAY_SECONDS - 1.) / 55.).clamp(0., 1.);
    1. + 0.8 * progress * progress * (3. - 2. * progress)
}
#[derive(Resource, Debug, Clone, Copy)]
pub struct MapView {
    pub scale: f32,
}
impl Default for MapView {
    fn default() -> Self {
        Self { scale: 1. }
    }
}
impl MapView {
    pub fn to_ui(self, point: Vec2) -> Vec2 {
        point / self.scale
    }
}
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ViewUpdate;
pub struct MapViewPlugin;
impl Plugin for MapViewPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<MapView>().add_systems(
            Update,
            update_view
                .in_set(ViewUpdate)
                .after(crate::session::SessionActionsSet)
                .before(crate::input::MapInputSet)
                .before(crate::vehicle_input::VehicleInputSet),
        );
    }
}
fn update_view(
    clock: Res<GameClock>,
    mode: Res<ModeSelection>,
    mut view: ResMut<MapView>,
    mut cameras: Query<&mut Projection, With<MapCamera>>,
) {
    let scale = if mode.active == GameMode::Creative {
        1.
    } else {
        city_scale(clock.elapsed)
    };
    if view.scale != scale {
        view.scale = scale;
    }
    for mut projection in &mut cameras {
        if let Projection::Orthographic(projection) = &mut *projection
            && projection.scale != scale
        {
            projection.scale = scale;
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn expansion_has_a_hold_smooth_endpoints_and_monotonic_bounded_growth() {
        assert_eq!(city_scale(0.), 1.);
        assert_eq!(city_scale(DAY_SECONDS), 1.);
        assert_eq!(city_scale(56. * DAY_SECONDS), 1.8);
        assert_eq!(city_scale(1000. * DAY_SECONDS), 1.8);
        let mut previous = 1.;
        for step in 0..1000 {
            let scale = city_scale(step as f32);
            assert!(scale >= previous && (1. ..=1.8).contains(&scale));
            previous = scale;
        }
        assert!(city_scale(DAY_SECONDS + 0.01) - 1. < 0.00001);
        assert!(1.8 - city_scale(56. * DAY_SECONDS - 0.01) < 0.00001);
    }
    #[test]
    fn session_pause_menu_restart_and_creative_keep_camera_and_clock_consistent() {
        use crate::{
            input::PointerState,
            network::Network,
            passengers::PassengersPlugin,
            session::{SessionAction, SessionPlugin},
            simulation::SimulationPlugin,
            state::*,
            stations::StationsPlugin,
        };
        use bevy::{state::app::StatesPlugin, time::TimeUpdateStrategy};
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            StatesPlugin,
            bevy::input::InputPlugin,
            GameStatePlugin,
            StationsPlugin,
            SimulationPlugin,
            PassengersPlugin,
            SessionPlugin,
            MapViewPlugin,
        ))
        .init_resource::<Network>()
        .init_resource::<PointerState>()
        .insert_resource(TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_secs_f64(1. / 60.),
        ));
        let camera = app
            .world_mut()
            .spawn((
                MapCamera,
                Projection::Orthographic(OrthographicProjection::default_2d()),
            ))
            .id();
        app.update();
        app.world_mut().resource_mut::<ModeSelection>().selected = GameMode::Endless;
        app.world_mut().write_message(SessionAction::NewGame);
        app.update();
        app.update();
        app.world_mut().resource_mut::<GameClock>().elapsed = 28. * DAY_SECONDS;
        app.update();
        let scale = app.world().resource::<MapView>().scale;
        assert!(scale > 1.3 && scale < 1.5);
        if let Projection::Orthographic(projection) = app.world().get::<Projection>(camera).unwrap()
        {
            assert_eq!(projection.scale, scale);
        } else {
            panic!("Expected orthographic camera");
        }
        app.world_mut().write_message(SessionAction::Pause);
        app.update();
        app.update();
        let frozen = app.world().resource::<MapView>().scale;
        for _ in 0..30 {
            app.update();
        }
        assert_eq!(app.world().resource::<MapView>().scale, frozen);
        app.world_mut().write_message(SessionAction::Menu);
        app.update();
        app.update();
        assert_eq!(app.world().resource::<MapView>().scale, frozen);
        app.world_mut().write_message(SessionAction::Resume);
        app.update();
        app.update();
        for _ in 0..30 {
            app.update();
        }
        assert!(app.world().resource::<MapView>().scale > frozen);
        app.world_mut().write_message(SessionAction::NewGame);
        app.update();
        app.update();
        assert_eq!(app.world().resource::<MapView>().scale, 1.);
        app.world_mut().resource_mut::<ModeSelection>().active = GameMode::Creative;
        app.world_mut().resource_mut::<GameClock>().elapsed = 1000.;
        app.update();
        assert_eq!(app.world().resource::<MapView>().scale, 1.);
    }
}

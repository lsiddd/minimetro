//! Time-driven map expansion; HUD coordinates remain independent of world scale.
use crate::{
    game::{
        expansion::city_scale_for,
        modes::{GameMode, ModeSelection},
        state::GameClock,
    },
    presentation::scene::MapCamera,
};
use bevy::prelude::*;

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
                .after(crate::application::session::SessionActionsSet)
                .before(crate::presentation::input::MapInputSet)
                .before(crate::presentation::vehicle_input::VehicleInputSet),
        );
    }
}
fn update_view(
    clock: Res<GameClock>,
    mode: Res<ModeSelection>,
    maps: Option<Res<crate::game::maps::MapSelection>>,
    mut view: ResMut<MapView>,
    mut cameras: Query<&mut Projection, With<MapCamera>>,
) {
    let scale = if mode.active == GameMode::Creative {
        1.
    } else {
        city_scale_for(
            clock.elapsed,
            maps.as_ref()
                .map_or(crate::game::maps::CityMap::Procedural, |maps| maps.active),
        )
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
    use crate::game::expansion::city_scale;
    use crate::game::state::DAY_SECONDS;
    #[test]
    fn expansion_has_a_hold_smooth_endpoints_and_monotonic_bounded_growth() {
        assert_eq!(city_scale(0.), 1.);
        assert_eq!(city_scale(DAY_SECONDS), 1.);
        assert_eq!(city_scale(56. * DAY_SECONDS), 1.8);
        assert_eq!(city_scale(1000. * DAY_SECONDS), 1.8);
        let mut previous = 1.;
        for step in 0..1000 {
            let scale = city_scale(step as f64);
            assert!(scale >= previous && (1. ..=1.8).contains(&scale));
            previous = scale;
        }
        assert!(city_scale(DAY_SECONDS + 0.01) - 1. < 0.00001);
        assert!(1.8 - city_scale(56. * DAY_SECONDS - 0.01) < 0.00001);
    }
    #[test]
    fn session_pause_menu_restart_and_creative_keep_camera_and_clock_consistent() {
        use crate::application::session::SessionAction;
        use crate::application::session::SessionPlugin;
        use crate::game::network::Network;
        use crate::game::passengers::PassengersPlugin;
        use crate::game::simulation::SimulationPlugin;
        use crate::game::state::*;
        use crate::game::stations::StationsPlugin;

        use bevy::{state::app::StatesPlugin, time::TimeUpdateStrategy};
        let mut app = App::new();
        app.add_plugins((
            crate::test_support::minimal_plugins(),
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
        .add_plugins((
            crate::presentation::interaction::InteractionPlugin,
            crate::presentation::keyboard::KeyboardActionsPlugin,
        ))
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

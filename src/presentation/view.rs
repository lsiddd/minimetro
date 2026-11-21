//! Time-driven map expansion; HUD coordinates remain independent of world scale.
use crate::{
    game::{
        expansion::city_scale_for,
        modes::{GameMode, ModeSelection},
        state::GameClock,
    },
    presentation::scene::MapCamera,
};
use bevy::{camera::ScalingMode, prelude::*};

#[derive(Resource, Debug, Clone, Copy)]
pub struct MapView {
    pub scale: f32,
    pub center: Vec2,
}
impl Default for MapView {
    fn default() -> Self {
        Self {
            scale: 1.,
            center: Vec2::ZERO,
        }
    }
}
impl MapView {
    pub fn to_ui(self, point: Vec2) -> Vec2 {
        (point - self.center) / self.scale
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
type ViewContext<'w> = (
    Res<'w, GameClock>,
    Res<'w, ModeSelection>,
    Option<Res<'w, crate::game::maps::MapSelection>>,
    Option<Res<'w, crate::game::state::GameResult>>,
    Option<Res<'w, State<crate::game::state::GameState>>>,
    Option<Res<'w, crate::application::settings::UserPreferences>>,
);
fn update_view(
    context: ViewContext,
    mut view: ResMut<MapView>,
    mut cameras: Query<(&mut Projection, Option<&mut Transform>), With<MapCamera>>,

    stations: Query<&crate::game::stations::Station>,
    time: Res<Time<Real>>,
    mut focus_elapsed: Local<f32>,
) {
    let (clock, mode, maps, result, state, preferences) = context;
    let base_scale = if mode.active == GameMode::Creative {
        1.
    } else {
        city_scale_for(
            clock.elapsed,
            maps.as_ref()
                .map_or(crate::game::maps::CityMap::Procedural, |maps| maps.active),
        )
    };
    let failed = if state
        .as_ref()
        .is_some_and(|s| *s.get() == crate::game::state::GameState::GameOver)
    {
        result
            .as_ref()
            .and_then(|result| result.station)
            .and_then(|entity| stations.get(entity).ok())
            .map(|station| station.position)
    } else {
        None
    };
    let center = if let Some(point) = failed {
        *focus_elapsed = if preferences.as_ref().is_some_and(|p| p.reduced_motion) {
            0.8
        } else {
            (*focus_elapsed + time.delta_secs()).min(0.8)
        };
        let progress = *focus_elapsed / 0.8;
        point * (progress * progress * (3. - 2. * progress))
    } else {
        *focus_elapsed = 0.;
        Vec2::ZERO
    };
    let scale = base_scale * (1. - 0.4 * (*focus_elapsed / 0.8));
    if view.center != center {
        view.center = center;
    }
    if view.scale != scale {
        view.scale = scale;
    }
    for (mut projection, transform) in &mut cameras {
        if let Some(mut transform) = transform {
            transform.translation.x = center.x;
            transform.translation.y = center.y;
        }
        if let Projection::Orthographic(projection) = &mut *projection {
            if projection.scale != scale {
                projection.scale = scale;
            }
            let min_width = crate::game::expansion::projection_min_width(
                maps.as_ref()
                    .map_or(crate::game::maps::CityMap::Procedural, |maps| maps.active),
            );
            let mode = ScalingMode::AutoMin {
                min_width,
                min_height: 800.,
            };
            if !matches!(projection.scaling_mode,ScalingMode::AutoMin{min_width:width,min_height:height} if width==min_width && height==800.)
            {
                projection.scaling_mode = mode;
            }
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

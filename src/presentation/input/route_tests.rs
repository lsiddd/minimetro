//! Exercise real pointer systems and HUD labels without Winit, rendering or saves.
use super::*;
use crate::{
    application::session::SessionActionsSet,
    game::{
        fleet::Fleet,
        maps::{CityMap, MapSelection},
        modes::GameMode,
        network::Line,
        stations::{Shape, Station},
        terrain::{TunnelBudget, TunnelUsage},
    },
    presentation::{interaction::InteractionPlugin, vehicle_input::VehicleInputPlugin},
};
use bevy::{camera::CameraProjection, time::TimeUpdateStrategy};

pub(super) struct Fixture {
    pub app: App,
    window: Entity,
    camera: Entity,
    pub stations: [Entity; 4],
}
impl Fixture {
    pub fn new() -> Self {
        let mut app = crate::build_seeded_headless_app(42);
        app.add_plugins((
            bevy::input::InputPlugin,
            TransformPlugin,
            InteractionPlugin,
            MapInputPlugin,
            VehicleInputPlugin,
        ))
        .insert_resource(TimeUpdateStrategy::ManualDuration(
            std::time::Duration::ZERO,
        ))
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<ColorMaterial>>()
        .init_resource::<Assets<Font>>()
        .init_resource::<crate::presentation::photo::Photo>()
        .add_plugins(crate::presentation::ui::GameUiPlugin)
        .configure_sets(Update, MapInputSet.after(SessionActionsSet));
        let mut projection = OrthographicProjection {
            scaling_mode: bevy::camera::ScalingMode::Fixed {
                width: 1280.,
                height: 800.,
            },
            ..OrthographicProjection::default_2d()
        };
        projection.update(1280., 800.);
        let camera = app
            .world_mut()
            .spawn((
                MapCamera,
                Camera {
                    computed: bevy::camera::ComputedCameraValues {
                        clip_from_view: projection.get_clip_from_view(),
                        target_info: Some(bevy::camera::RenderTargetInfo {
                            physical_size: UVec2::new(1280, 800),
                            scale_factor: 1.,
                        }),
                        ..default()
                    },
                    ..default()
                },
                Projection::Orthographic(projection),
                Transform::default(),
            ))
            .id();
        let window = app
            .world_mut()
            .spawn((
                Window {
                    resolution: (1280, 800).into(),
                    focused: true,
                    ..default()
                },
                PrimaryWindow,
            ))
            .id();
        app.update();
        let world = app.world_mut();
        let old = world
            .query_filtered::<Entity, With<Station>>()
            .iter(world)
            .collect::<Vec<_>>();
        for entity in old {
            world.despawn(entity);
        }
        world.resource_mut::<MapSelection>().active = CityMap::London;
        world.resource_mut::<MapSelection>().selected = CityMap::London;
        world.resource_mut::<Fleet>().locomotives = 0;
        *world.resource_mut::<crate::game::terrain::Terrain>() = CityMap::London.terrain();
        *world.resource_mut::<TunnelBudget>() = TunnelBudget { total: 3 };
        world
            .resource_mut::<NextState<GameState>>()
            .set(GameState::Playing);
        // The eastern Thames reach lies at y=-10. These points are dry land on
        // opposite banks, separated from both the HUD and the U bend.
        let stations = [
            Vec2::new(80., 90.),
            Vec2::new(240., 90.),
            Vec2::new(240., -100.),
            Vec2::new(400., -100.),
        ]
        .map(|position| {
            world
                .spawn(Station {
                    shape: Shape::Circle,
                    position,
                })
                .id()
        });
        app.update();
        app.update();
        Self {
            app,
            window,
            camera,
            stations,
        }
    }
    pub fn point(&self, station: Entity) -> Vec2 {
        self.app.world().get::<Station>(station).unwrap().position
    }
    pub fn zoom(&mut self, scale: f32) {
        let mut projection = OrthographicProjection {
            scale,
            scaling_mode: bevy::camera::ScalingMode::Fixed {
                width: 1280.,
                height: 800.,
            },
            ..OrthographicProjection::default_2d()
        };
        projection.update(1280., 800.);
        let matrix = projection.get_clip_from_view();
        let world = self.app.world_mut();
        *world.get_mut::<Projection>(self.camera).unwrap() = Projection::Orthographic(projection);
        world
            .get_mut::<Camera>(self.camera)
            .unwrap()
            .computed
            .clip_from_view = matrix;
    }
    pub fn pointer(&mut self, point: Vec2, press: Option<bool>) {
        let world = self.app.world_mut();
        let camera = world.get::<Camera>(self.camera).unwrap();
        let global = world.get::<GlobalTransform>(self.camera).unwrap();
        let cursor = camera.world_to_viewport(global, point.extend(0.)).unwrap();
        world
            .get_mut::<Window>(self.window)
            .unwrap()
            .set_cursor_position(Some(cursor));
        let mut mouse = world.resource_mut::<ButtonInput<MouseButton>>();
        // InputPlugin clears edge flags; no OS input plugin runs in this fixture.
        mouse.clear();
        if let Some(press) = press {
            if press {
                mouse.press(MouseButton::Left);
            } else {
                mouse.release(MouseButton::Left);
            }
        }
        // Run Update directly so InputPlugin does not discard the injected edges.
        self.app.world_mut().run_schedule(Update);
        self.app.world_mut().run_schedule(PostUpdate);
    }
    pub fn drag(&mut self, from: Entity, to: Entity) {
        self.pointer(self.point(from), Some(true));
        self.pointer(self.point(to), None);
        self.pointer(self.point(to), Some(false));
    }
}

#[test]
fn stock_buttons_keep_their_screen_positions_during_planning_pause() {
    use crate::{application::session::SessionAction, presentation::interaction::UiButton};
    let mut f = Fixture::new();
    for (size, origin) in [
        (UVec2::new(640, 360), UVec2::new(120, 80)),
        (UVec2::new(2340, 1080), UVec2::ZERO),
    ] {
        let window_size = if origin == UVec2::ZERO {
            size
        } else {
            UVec2::new(1280, 800)
        };
        let viewport = size.as_vec2();
        let mut projection = OrthographicProjection {
            scaling_mode: bevy::camera::ScalingMode::AutoMin {
                min_width: 1000.,
                min_height: 800.,
            },
            ..OrthographicProjection::default_2d()
        };
        projection.update(viewport.x, viewport.y);
        let world = f.app.world_mut();
        world
            .get_mut::<Window>(f.window)
            .unwrap()
            .resolution
            .set(window_size.x as f32, window_size.y as f32);
        let mut camera = world.get_mut::<Camera>(f.camera).unwrap();
        camera.computed.target_info.as_mut().unwrap().physical_size = window_size;
        camera.viewport = (origin != UVec2::ZERO).then_some(bevy::camera::Viewport {
            physical_position: origin,
            physical_size: size,
            ..default()
        });
        camera.computed.clip_from_view = projection.get_clip_from_view();
        *world.get_mut::<Projection>(f.camera).unwrap() = Projection::Orthographic(projection);
        for state in [GameState::Playing, GameState::Paused] {
            f.app
                .world_mut()
                .resource_mut::<NextState<GameState>>()
                .set(state);
            f.app.update();
            let world = f.app.world_mut();
            let mut buttons = world.query::<(&UiButton, &GlobalTransform)>();
            let layout = *world.resource::<crate::presentation::layout::HudLayout>();
            assert_eq!(layout.half_size, viewport * 0.5);
            let camera = world.get::<Camera>(f.camera).unwrap();
            let transform = world.get::<GlobalTransform>(f.camera).unwrap();
            for (slot, action) in [
                (0, SessionAction::DeployTrain),
                (1, SessionAction::AttachCarriage),
                (2, SessionAction::PlaceInterchange),
                (4, SessionAction::RecallTrain),
            ] {
                let (_, button) = buttons
                    .iter(world)
                    .find(|(button, _)| button.action == action)
                    .unwrap();
                let actual = camera
                    .world_to_viewport(transform, button.translation())
                    .unwrap();
                let expected =
                    origin.as_vec2() + viewport * 0.5 + layout.resource(slot) * Vec2::new(1., -1.);
                assert!(
                    actual.distance(expected) < 0.1,
                    "{action:?} on {size:?} in {state:?}: expected {expected:?}, got {actual:?}"
                );
            }
        }
        if origin != UVec2::ZERO {
            let world = f.app.world_mut();
            world
                .get_mut::<Window>(f.window)
                .unwrap()
                .set_cursor_position(Some(Vec2::splat(10.)));
            world.run_schedule(Update);
            assert!(world.resource::<PointerState>().position.is_none());
        }
    }
}

#[test]
fn a_click_in_overlapping_touch_targets_uses_only_the_visible_button() {
    use crate::{application::session::SessionAction, presentation::interaction::UiButton};
    let mut f = Fixture::new();
    for (x, action) in [
        (140., SessionAction::ToggleNight),
        (156., SessionAction::ToggleAudio),
    ] {
        f.app.world_mut().spawn((
            UiButton {
                action,
                size: Vec2::splat(14.),
            },
            Transform::from_xyz(x, 160., 52.),
        ));
    }
    f.app.world_mut().run_schedule(PostUpdate);
    let mut cursor = f
        .app
        .world()
        .resource::<Messages<SessionAction>>()
        .get_cursor_current();
    f.pointer(Vec2::new(154., 160.), Some(true));
    let actions: Vec<_> = cursor
        .read(f.app.world().resource::<Messages<SessionAction>>())
        .copied()
        .collect();
    assert_eq!(actions, [SessionAction::ToggleAudio]);
}

#[test]
fn rebuilding_the_hud_does_not_place_click_targets_at_the_map_origin() {
    use crate::application::{session::SessionAction, settings::Appearance};
    let mut f = Fixture::new();
    f.app.world_mut().resource_mut::<Appearance>().night = true;
    let mut cursor = f
        .app
        .world()
        .resource::<Messages<SessionAction>>()
        .get_cursor_current();
    f.pointer(Vec2::ZERO, Some(true));
    let actions: Vec<_> = cursor
        .read(f.app.world().resource::<Messages<SessionAction>>())
        .collect();
    assert!(actions.is_empty(), "unexpected actions {actions:?}");
    assert!(
        f.app
            .world()
            .resource::<crate::presentation::vehicle_input::VehicleDragState>()
            .drag
            .is_none()
    );
}

#[test]
fn releasing_inside_the_station_hit_area_finishes_a_route() {
    for interchange in [false, true] {
        let mut f = Fixture::new();
        let [a, b, _, _] = f.stations;
        if interchange {
            f.app
                .world_mut()
                .entity_mut(b)
                .insert(crate::game::interchanges::Interchange);
        }
        let offset = station_hit_radius(interchange, 1.) - 2.;
        f.pointer(f.point(a), Some(true));
        f.pointer(f.point(b) - Vec2::X * offset, Some(false));
        assert_eq!(f.app.world().resource::<Network>().lines[0].stops, [a, b]);
    }
}

#[test]
fn cancel_gestures_do_not_also_remove_a_stop_from_the_committed_line() {
    use crate::game::creative::{CreativeEditor, EditorTool};
    use crate::presentation::creative_input::CreativeInputPlugin;
    for creative in [false, true] {
        let mut f = Fixture::new();
        let [a, b, _, _] = f.stations;
        f.app.world_mut().resource_mut::<Network>().lines[0].stops = vec![a, b];
        if creative {
            f.app.add_plugins(CreativeInputPlugin);
            f.app
                .world_mut()
                .resource_mut::<crate::game::modes::ModeSelection>()
                .active = GameMode::Creative;
            f.app.world_mut().resource_mut::<CreativeEditor>().tool = EditorTool::Add;
            f.pointer(f.point(b), None);
        } else {
            f.pointer(f.point(b), Some(true));
            assert!(f.app.world().resource::<PointerState>().draft.is_some());
        }
        f.app
            .world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Right);
        f.app.world_mut().run_schedule(Update);
        assert_eq!(f.app.world().resource::<Network>().lines[0].stops, [a, b]);
        assert_eq!(
            f.app.world().resource::<CreativeEditor>().tool,
            EditorTool::Routes
        );
        assert!(f.app.world().resource::<PointerState>().draft.is_none());
    }
}

#[test]
fn right_clicking_an_unrelated_station_preserves_a_loop() {
    let mut f = Fixture::new();
    let [a, b, c, d] = f.stations;
    let route = Line {
        stops: vec![a, b, c],
        closed: true,
    };
    f.app.world_mut().resource_mut::<Network>().lines[0] = route.clone();
    f.pointer(f.point(d), None);
    f.app
        .world_mut()
        .resource_mut::<ButtonInput<MouseButton>>()
        .press(MouseButton::Right);
    f.app.world_mut().run_schedule(Update);
    assert_eq!(f.app.world().resource::<Network>().lines[0], route);
}

#[test]
fn dragging_an_unselected_terminal_station_extends_its_existing_line() {
    for other_colour_used in [false, true] {
        let mut f = Fixture::new();
        let [a, b, c, d] = f.stations;
        {
            let mut network = f.app.world_mut().resource_mut::<Network>();
            network.lines[0] = Line {
                stops: vec![a, b],
                closed: false,
            };
            network.selected = 1;
            if other_colour_used {
                network.lines[1] = Line {
                    stops: vec![a, c, d],
                    closed: false,
                };
            }
        }
        f.drag(b, c);
        let network = f.app.world().resource::<Network>();
        assert_eq!(network.lines[0].stops, vec![a, b, c]);
        assert_eq!(
            network.lines[1].stops,
            if other_colour_used {
                vec![a, c, d]
            } else {
                vec![]
            }
        );
    }
}

#[test]
fn an_enlarged_terminal_handle_remains_pickable_at_small_screen_scales() {
    let mut f = Fixture::new();
    f.zoom(2.);
    let [a, b, c, _] = f.stations;
    f.app.world_mut().resource_mut::<Network>().lines[0].stops = vec![a, b];
    f.app.world_mut().resource_mut::<Network>().selected = 1;
    f.app
        .world_mut()
        .resource_mut::<PointerState>()
        .highlight_line = true;
    // This point is 18 world units (9 logical pixels) from the visible handle,
    // outside the old fixed 13-world-unit hit region.
    f.pointer(f.point(b) + Vec2::new(28., 18.), Some(true));
    assert_eq!(
        f.app
            .world()
            .resource::<PointerState>()
            .draft
            .as_ref()
            .unwrap()
            .line,
        0
    );
    f.pointer(f.point(c), None);
    f.pointer(f.point(c), Some(false));
    assert_eq!(
        f.app.world().resource::<Network>().lines[0].stops,
        vec![a, b, c]
    );
}

#[test]
fn london_pointer_crossing_consumes_stock_and_displays_the_remaining_tunnels() {
    let mut f = Fixture::new();
    let [_, a, b, _] = f.stations;
    f.drag(a, b);
    assert_eq!(
        f.app.world().resource::<TunnelUsage>(),
        &TunnelUsage {
            used: 1,
            available: 2
        }
    );
    // The label should settle on the next Update after the route's PostUpdate.
    f.pointer(f.point(b), None);
    crate::presentation::ui::tests::assert_tunnel_label(f.app.world_mut(), "2");
}

#[test]
fn each_colour_consumes_a_tunnel_budget_rejects_excess_and_removal_returns_stock() {
    let mut f = Fixture::new();
    let [_, a, b, _] = f.stations;
    f.app.world_mut().resource_mut::<Network>().unlocked = 4;
    for line in 0..3 {
        f.app.world_mut().resource_mut::<Network>().selected = line;
        f.app
            .world_mut()
            .resource_mut::<PointerState>()
            .highlight_line = true;
        f.drag(a, b);
        assert_eq!(f.app.world().resource::<TunnelUsage>().available, 2 - line);
        f.pointer(f.point(b), None);
        crate::presentation::ui::tests::assert_tunnel_label(
            f.app.world_mut(),
            &(2 - line).to_string(),
        );
    }
    f.app.world_mut().resource_mut::<Network>().selected = 3;
    f.app
        .world_mut()
        .resource_mut::<PointerState>()
        .highlight_line = true;
    f.drag(a, b);
    assert!(
        f.app.world().resource::<Network>().lines[3]
            .stops
            .is_empty()
    );
    assert_eq!(
        f.app.world().resource::<PointerState>().error,
        Some(TunnelError::Insufficient {
            required: 4,
            total: 3
        })
    );
    f.app
        .world_mut()
        .resource_mut::<crate::application::settings::UserPreferences>()
        .language = crate::application::settings::Language::English;
    f.pointer(f.point(b), None);
    let world = f.app.world_mut();
    assert!(
        world
            .query::<&Text2d>()
            .iter(world)
            .any(|label| { label.0 == "Not enough tunnels: 4 required, 3 available in total" })
    );
    // Use the production keyboard route deletion, with no trains occupying rails.
    f.app.world_mut().resource_mut::<Network>().selected = 1;
    f.app
        .world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::Backspace);
    f.pointer(f.point(b), None);
    f.app
        .world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .reset(KeyCode::Backspace);
    assert_eq!(f.app.world().resource::<TunnelUsage>().available, 1);
    f.pointer(f.point(b), None);
    crate::presentation::ui::tests::assert_tunnel_label(f.app.world_mut(), "1");
}

#[test]
fn canceling_a_crossing_does_not_consume_a_tunnel_or_replace_the_route() {
    let mut f = Fixture::new();
    let [_, a, b, _] = f.stations;
    f.pointer(f.point(a), Some(true));
    f.pointer(f.point(b), None);
    assert!(f.app.world().resource::<PointerState>().draft.is_some());
    f.app
        .world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::Escape);
    f.pointer(f.point(b), Some(false));
    assert!(
        f.app.world().resource::<Network>().lines[0]
            .stops
            .is_empty()
    );
    assert_eq!(f.app.world().resource::<TunnelUsage>().available, 3);
    crate::presentation::ui::tests::assert_tunnel_label(f.app.world_mut(), "3");
}

#[test]
fn either_end_can_grow_and_an_unconnected_station_uses_a_free_colour() {
    let mut f = Fixture::new();
    let [a, b, c, d] = f.stations;
    f.drag(b, c);
    f.drag(b, a);
    f.drag(c, d);
    assert_eq!(
        f.app.world().resource::<Network>().lines[0].stops,
        vec![a, b, c, d]
    );
    // An occupied selected colour must not prevent creating another line.
    let e = f
        .app
        .world_mut()
        .spawn(Station {
            shape: Shape::Square,
            position: Vec2::new(-80., 90.),
        })
        .id();
    f.drag(e, a);
    assert_eq!(
        f.app.world().resource::<Network>().lines[1].stops,
        vec![e, a]
    );
}

#[test]
fn explicitly_chosen_free_colour_can_branch_from_an_existing_terminal() {
    for scale in [0.4, 1., 2.] {
        let mut f = Fixture::new();
        f.zoom(scale);
        let [a, b, c, _] = f.stations;
        f.drag(a, b);
        f.app.world_mut().resource_mut::<Network>().selected = 1;
        f.app
            .world_mut()
            .resource_mut::<PointerState>()
            .highlight_line = true;
        f.drag(b, c);
        let network = f.app.world().resource::<Network>();
        assert_eq!(network.lines[0].stops, vec![a, b]);
        assert_eq!(network.lines[1].stops, vec![b, c]);
    }
}

#[test]
fn a_train_near_a_terminal_does_not_steal_the_station_drag() {
    let mut f = Fixture::new();
    let [a, b, c, _] = f.stations;
    f.app.world_mut().resource_mut::<Network>().lines[0].stops = vec![a, b];
    let position = f.point(b);
    f.app.world_mut().spawn((
        crate::game::simulation::Train {
            track_revision: 0,
            line: 0,
            distance: 0.,
            direction: 1,
            dwell: 0.8,
        },
        Transform::from_translation(position.extend(0.)),
    ));
    f.pointer(position + Vec2::X * 14., Some(true));
    assert!(
        f.app
            .world()
            .resource::<crate::presentation::vehicle_input::VehicleDragState>()
            .drag
            .is_none()
    );
    f.pointer(f.point(c), None);
    f.pointer(f.point(c), Some(false));
    assert_eq!(
        f.app.world().resource::<Network>().lines[0].stops,
        vec![a, b, c]
    );
}

#[test]
fn extreme_still_extends_endpoints_and_forbids_shortening() {
    let mut f = Fixture::new();
    let [a, b, c, _] = f.stations;
    f.app
        .world_mut()
        .resource_mut::<crate::game::modes::ModeSelection>()
        .active = GameMode::Extreme;
    f.app.world_mut().resource_mut::<Network>().lines[0].stops = vec![a, b];
    f.app.world_mut().resource_mut::<Network>().selected = 1;
    f.drag(b, c);
    f.drag(c, b);
    assert_eq!(
        f.app.world().resource::<Network>().lines[0].stops,
        vec![a, b, c]
    );
}

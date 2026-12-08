//! Exercise the production route renderer without a GPU or a window.
use super::super::setup_assets;
use super::*;
use crate::game::stations::Shape;

fn fixture() -> (App, [Entity; 3]) {
    let mut app = App::new();
    app.add_plugins(crate::test_support::minimal_plugins())
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<ColorMaterial>>()
        .init_resource::<crate::presentation::palette::LineMaterials>()
        .init_resource::<crate::presentation::appearance::ThemeMaterials>()
        .init_resource::<Network>()
        .init_resource::<crate::presentation::input::PointerState>()
        .add_systems(Startup, setup_assets)
        .add_systems(Update, (draw_routes, draw_hover));
    let ids = [Vec2::ZERO, Vec2::new(130., 0.), Vec2::new(260., 60.)].map(|position| {
        app.world_mut()
            .spawn(Station {
                shape: Shape::Circle,
                position,
            })
            .id()
    });
    app.world_mut().resource_mut::<Network>().lines[0].stops = ids.to_vec();
    app.update();
    app.update();
    (app, ids)
}

fn visuals(app: &mut App) -> Vec<Entity> {
    let world = app.world_mut();
    let mut ids = world
        .query_filtered::<Entity, With<RouteVisual>>()
        .iter(world)
        .collect::<Vec<_>>();
    ids.sort_unstable();
    ids
}

#[test]
fn releasing_the_last_occupied_old_leg_removes_its_visual_without_pointer_movement() {
    let (mut app, ids) = fixture();
    app.world_mut().resource_mut::<Network>().lines[0] = default();
    let vehicle = app
        .world_mut()
        .spawn((
            Train {
                track_revision: 0,
                line: 0,
                distance: 60.,
                direction: 1,
                dwell: 0.,
            },
            RailLeg {
                from: ids[0],
                to: ids[1],
                path: TrackPath::between(Vec2::ZERO, Vec2::new(130., 0.)),
            },
        ))
        .id();
    app.update();
    assert_eq!(
        visuals(&mut app).len(),
        1,
        "An occupied rail must stay visible"
    );
    app.update();
    app.world_mut().despawn(vehicle);
    app.update();
    assert!(
        visuals(&mut app).is_empty(),
        "A released rail must disappear immediately"
    );
}

#[test]
fn a_redraw_distinguishes_an_occupied_former_track_from_the_new_route_and_train() {
    let (mut app, [a, b, c]) = fixture();
    app.add_systems(PostUpdate, super::super::draw_trains);
    let d = app
        .world_mut()
        .spawn(Station {
            shape: Shape::Square,
            position: Vec2::new(370., 20.),
        })
        .id();
    app.world_mut().resource_mut::<Network>().lines[0].stops = vec![c, d];
    let mut spawn = |from, to| {
        let world = app.world_mut();
        let path = TrackPath::between(
            world.get::<Station>(from).unwrap().position,
            world.get::<Station>(to).unwrap().position,
        );
        world
            .spawn((
                Train {
                    track_revision: 0,
                    line: 0,
                    distance: 1.,
                    direction: 1,
                    dwell: 0.,
                },
                RailLeg { from, to, path },
                Transform::default(),
            ))
            .id()
    };
    let old = spawn(a, b);
    let new = spawn(c, d);
    app.update();
    let (active, retired) = {
        let assets = app.world().resource::<VectorAssets>();
        (assets.lines[0].id(), assets.retired_lines[0].id())
    };
    let check_body = |app: &mut App, train, expected| {
        let world = app.world_mut();
        let (_, children) = world
            .query::<(&super::super::TrainUnit, &Children)>()
            .iter(world)
            .find(|(unit, _)| unit.train == train)
            .unwrap();
        let material = world
            .get::<MeshMaterial2d<ColorMaterial>>(children[0])
            .unwrap();
        assert_eq!(material.0.id(), expected);
    };
    {
        let world = app.world_mut();
        let rails = world
            .query_filtered::<(&MeshMaterial2d<ColorMaterial>, &Transform), With<RouteVisual>>()
            .iter(world)
            .map(|(m, t)| (m.0.id(), t.translation.z))
            .collect::<Vec<_>>();
        let old_layers: Vec<_> = rails
            .iter()
            .filter(|(m, _)| *m == retired)
            .map(|(_, z)| *z)
            .collect();
        assert_eq!(old_layers.len(), 1);
        assert!(
            rails
                .iter()
                .any(|(m, z)| *m == active && *z > old_layers[0])
        );
    }
    check_body(&mut app, old, retired);
    check_body(&mut app, new, active);
    app.world_mut().resource_mut::<Network>().lines[0].stops = vec![a, b];
    app.update();
    check_body(&mut app, old, active);
    check_body(&mut app, new, retired);
}

#[test]
fn idle_pointer_motion_keeps_route_entities_and_allocates_no_meshes() {
    let (mut app, ids) = fixture();
    let before = visuals(&mut app);
    assert!(!before.is_empty());
    let meshes = app.world().resource::<Assets<Mesh>>().len();
    let started = std::time::Instant::now();
    for index in 0..240 {
        let mut pointer = app.world_mut().resource_mut::<PointerState>();
        pointer.position = Some(Vec2::new(index as f32, 100.));
        pointer.hovered = (index % 2 == 0).then_some(ids[0]);
        app.update();
    }
    let added = app.world().resource::<Assets<Mesh>>().len() - meshes;
    println!(
        "240 idle pointer frames: {} new meshes, {:?} CPU time",
        added,
        started.elapsed()
    );
    assert_eq!(added, 0, "Hovering must not rebuild the track meshes");
    assert_eq!(visuals(&mut app), before);
}

#[test]
fn station_hover_tracks_position_tool_color_and_cursor_exit_without_rebuilding_rails() {
    let (mut app, ids) = fixture();
    let rails = visuals(&mut app);
    app.world_mut().resource_mut::<PointerState>().hovered = Some(ids[1]);
    app.update();
    let hovered = |app: &mut App| {
        let world = app.world_mut();
        let mut rings = world.query_filtered::<
            (&Transform, &Mesh2d, &MeshMaterial2d<ColorMaterial>),
            With<HoverVisual>,
        >();
        let (transform, mesh, material) = rings.single(world).unwrap();
        let mesh = world.resource::<Assets<Mesh>>().get(&mesh.0).unwrap();
        let positions = mesh
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .unwrap()
            .as_float3()
            .unwrap();
        let radii = positions.iter().map(|p| Vec3::from(*p).length());
        let inner = radii.clone().fold(f32::INFINITY, f32::min);
        let outer = radii.fold(0., f32::max);
        (
            transform.translation.truncate(),
            [inner.round(), outer.round()],
            material.0.id(),
        )
    };
    let normal = hovered(&mut app);
    assert_eq!(normal.0, Vec2::new(130., 0.));
    assert_eq!(normal.1, [18., 21.]);
    app.world_mut().resource_mut::<PointerState>().tool = MapTool::Interchange;
    app.update();
    let interchange = hovered(&mut app);
    assert_eq!(interchange.1, [30., 33.]);
    assert_ne!(normal.2, interchange.2);
    app.world_mut().get_mut::<Station>(ids[1]).unwrap().position = Vec2::new(140., 0.);
    app.update();
    assert_eq!(hovered(&mut app).0, Vec2::new(140., 0.));
    let moved_rails = visuals(&mut app);
    assert_ne!(
        moved_rails, rails,
        "Moving a station still updates the routes"
    );
    app.world_mut().resource_mut::<PointerState>().hovered = None;
    app.update();
    let world = app.world_mut();
    assert_eq!(
        world
            .query_filtered::<Entity, With<HoverVisual>>()
            .iter(world)
            .count(),
        0
    );
    assert_eq!(visuals(&mut app), moved_rails);
}

#[test]
fn draft_cursor_motion_and_cancellation_refresh_the_preview_without_changing_the_network() {
    let (mut app, ids) = fixture();
    let original = app.world().resource::<Network>().lines[0].clone();
    let rails = visuals(&mut app);
    app.world_mut().resource_mut::<PointerState>().draft =
        crate::game::network::Draft::begin(0, &original, ids[2]);
    app.world_mut().resource_mut::<PointerState>().position = Some(Vec2::new(320., 100.));
    app.update();
    let preview = visuals(&mut app);
    assert!(preview.len() > rails.len());
    app.world_mut().resource_mut::<PointerState>().position = Some(Vec2::new(350., 110.));
    app.update();
    assert_ne!(visuals(&mut app), preview);
    app.world_mut().resource_mut::<PointerState>().draft = None;
    app.update();
    assert_eq!(visuals(&mut app).len(), rails.len());
    assert_eq!(app.world().resource::<Network>().lines[0], original);
}

#[test]
fn moving_a_preview_reuses_unchanged_committed_meshes() {
    let (mut app, ids) = fixture();
    let existing = visuals(&mut app);
    let route = app.world().resource::<Network>().lines[0].clone();
    let draft = crate::game::network::Draft::begin(0, &route, ids[2]).unwrap();
    {
        let mut pointer = app.world_mut().resource_mut::<PointerState>();
        pointer.draft = Some(draft);
        pointer.position = Some(Vec2::new(350., 80.));
    }
    app.update();
    let committed = {
        let world = app.world_mut();
        world
            .query_filtered::<(Entity, &Mesh2d, &Transform), With<RouteVisual>>()
            .iter(world)
            .filter(|(entity, _, transform)| {
                existing.contains(entity) && transform.translation.z == 1.
            })
            .map(|(entity, mesh, _)| (entity, mesh.0.id()))
            .collect::<Vec<_>>()
    };
    assert!(!committed.is_empty());
    let before = visuals(&mut app);
    app.world_mut().resource_mut::<PointerState>().position = Some(Vec2::new(400., 130.));
    app.update();
    assert_ne!(visuals(&mut app), before, "preview geometry must change");
    for (entity, mesh) in committed {
        assert_eq!(
            app.world().get::<Mesh2d>(entity).unwrap().0.id(),
            mesh,
            "unchanged track geometry keeps its entity and mesh"
        );
    }
}

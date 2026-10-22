use super::*;
fn ids() -> [Entity; 5] {
    [1, 2, 3, 4, 5].map(Entity::from_bits)
}
fn point(path: &TrackPath, expected: Vec2) -> Vec2 {
    path.sample(path.project(expected).0).0
}
fn assert_simple(path: &TrackPath) {
    assert!(path.length.is_finite());
    assert!(path.points.iter().all(|point| point.is_finite()));
    for (index, a) in path.points.windows(2).enumerate() {
        for b in path.points.windows(2).skip(index + 2) {
            let ab = a[1] - a[0];
            let cd = b[1] - b[0];
            let denominator = ab.perp_dot(cd);
            if denominator.abs() < 0.00001 {
                continue;
            }
            let delta = b[0] - a[0];
            let t = delta.perp_dot(cd) / denominator;
            let u = delta.perp_dot(ab) / denominator;
            assert!(
                !(0.0001..0.9999).contains(&t) || !(0.0001..0.9999).contains(&u),
                "Self crossing {a:?} / {b:?}"
            );
        }
    }
}
#[test]
fn express_and_local_services_get_distinct_lanes_across_an_intermediate_stop() {
    let [a, b, c, _, _] = ids();
    let positions = HashMap::from([
        (a, Vec2::new(-300., 0.)),
        (b, Vec2::ZERO),
        (c, Vec2::new(300., 0.)),
    ]);
    let mut network = Network::default();
    network.lines[0].stops = vec![a, c];
    network.lines[1].stops = vec![a, b, c];
    let express = path_for(&network, 0, a, c, |entity| positions.get(&entity).copied()).unwrap();
    for (from, to, x) in [(a, b, -150.), (b, c, 150.)] {
        let local = path_for(&network, 1, from, to, |entity| {
            positions.get(&entity).copied()
        })
        .unwrap();
        assert!(point(&express, Vec2::new(x, 0.)).distance(point(&local, Vec2::new(x, 0.))) > 12.);
        assert_simple(&local);
    }
    assert_simple(&express);
    assert_eq!(network.lines[0].stops, vec![a, c]);
}
#[test]
fn partial_sharing_fades_outside_the_common_interval_and_reverses_exactly() {
    let [a, b, c, d, _] = ids();
    let positions = HashMap::from([
        (a, Vec2::new(-300., 0.)),
        (b, Vec2::new(-100., 0.)),
        (c, Vec2::new(100., 0.)),
        (d, Vec2::new(300., 0.)),
    ]);
    let mut network = Network::default();
    network.lines[0].stops = vec![a, c];
    network.lines[1].stops = vec![d, b];
    let red = path_for(&network, 0, a, c, |entity| positions.get(&entity).copied()).unwrap();
    let yellow = path_for(&network, 1, b, d, |entity| positions.get(&entity).copied()).unwrap();
    assert!(point(&red, Vec2::ZERO).distance(point(&yellow, Vec2::ZERO)) > 12.);
    assert!(point(&red, Vec2::new(-250., 0.)).y.abs() < 0.001);
    assert!(point(&yellow, Vec2::new(250., 0.)).y.abs() < 0.001);
    let reverse = path_for(&network, 1, d, b, |entity| positions.get(&entity).copied()).unwrap();
    for step in 0..100 {
        let distance = yellow.length * step as f32 / 100.;
        assert!(
            yellow
                .sample(distance)
                .0
                .distance(reverse.sample(reverse.length - distance).0)
                < 0.002
        );
    }
}
#[test]
fn opposite_vertical_parameterizations_still_use_opposite_sides() {
    let [a, b, c, d, _] = ids();
    let positions = HashMap::from([
        (a, Vec2::new(-150., 150.)),
        (b, Vec2::new(0., -100.)),
        (c, Vec2::new(0., -150.)),
        (d, Vec2::new(0., -10.)),
    ]);
    let mut network = Network::default();
    network.lines[0].stops = vec![a, c];
    network.lines[1].stops = vec![b, d];
    let red = path_for(&network, 0, a, c, |entity| positions.get(&entity).copied()).unwrap();
    let yellow = path_for(&network, 1, b, d, |entity| positions.get(&entity).copied()).unwrap();
    let red_point = point(&red, Vec2::new(0., -60.));
    let yellow_point = point(&yellow, Vec2::new(0., -60.));
    assert!(
        red_point.x * yellow_point.x < 0.,
        "{red_point} / {yellow_point}"
    );
    assert!(red_point.distance(yellow_point) > 12.);
    assert_simple(&red);
    assert_simple(&yellow);
}
#[test]
fn shared_curves_with_different_endpoints_stay_separate_and_crossings_stay_crossings() {
    let [a, b, c, d, _] = ids();
    let positions = HashMap::from([
        (a, Vec2::new(-200., -100.)),
        (b, Vec2::new(-100., 0.)),
        (c, Vec2::new(200., 100.)),
        (d, Vec2::new(100., 100.)),
    ]);
    let mut network = Network::default();
    network.lines[0].stops = vec![a, c];
    network.lines[1].stops = vec![b, d];
    let red = path_for(&network, 0, a, c, |entity| positions.get(&entity).copied()).unwrap();
    let yellow = path_for(&network, 1, b, d, |entity| positions.get(&entity).copied()).unwrap();
    let corner = Vec2::new(-5., 95.);
    assert!(point(&red, corner).distance(point(&yellow, corner)) > 10.);
    assert_simple(&red);
    assert_simple(&yellow);
    let positions = HashMap::from([
        (a, Vec2::new(-100., 0.)),
        (b, Vec2::new(0., -100.)),
        (c, Vec2::new(100., 0.)),
        (d, Vec2::new(0., 100.)),
    ]);
    let red = path_for(&network, 0, a, c, |entity| positions.get(&entity).copied()).unwrap();
    assert_eq!(
        red.points,
        TrackPath::between(positions[&a], positions[&c]).points
    );
}
#[test]
fn preview_clones_and_station_position_changes_cannot_reuse_stale_cache_entries() {
    let [a, b, c, d, _] = ids();
    let mut positions = HashMap::from([
        (a, Vec2::new(-300., 0.)),
        (b, Vec2::new(-100., 0.)),
        (c, Vec2::new(100., 0.)),
        (d, Vec2::new(300., 0.)),
    ]);
    let mut network = Network::default();
    network.lines[0].stops = vec![a, c];
    let original = path_for(&network, 0, a, c, |entity| positions.get(&entity).copied()).unwrap();
    let mut preview = network.clone();
    preview.lines[1].stops = vec![b, d];
    let shifted = path_for(&preview, 0, a, c, |entity| positions.get(&entity).copied()).unwrap();
    assert_ne!(shifted.points, original.points);
    assert_eq!(
        path_for(&network, 0, a, c, |entity| positions.get(&entity).copied())
            .unwrap()
            .points,
        original.points
    );
    positions.insert(b, Vec2::new(-100., 60.));
    positions.insert(d, Vec2::new(300., 60.));
    assert_eq!(
        path_for(&preview, 0, a, c, |entity| positions.get(&entity).copied())
            .unwrap()
            .points,
        original.points
    );
}
#[test]
fn mixed_seven_colour_express_and_local_paths_do_not_fold() {
    let [a, b, c, d, _] = ids();
    let positions = HashMap::from([
        (a, Vec2::ZERO),
        (b, Vec2::new(75., 75.)),
        (c, Vec2::new(150., 150.)),
        (d, Vec2::new(300., 150.)),
    ]);
    let mut network = Network {
        unlocked: 7,
        ..default()
    };
    let routes = [
        vec![a, d],
        vec![a, b, c, d],
        vec![b, d],
        vec![a, c],
        vec![c, d],
        vec![b, c, d],
        vec![d, a],
    ];
    for (line, stops) in routes.into_iter().enumerate() {
        network.lines[line].stops = stops;
    }
    for (index, route) in network.lines.iter().enumerate() {
        for pair in route.stops.windows(2) {
            assert_simple(
                &path_for(&network, index, pair[0], pair[1], |entity| {
                    positions.get(&entity).copied()
                })
                .unwrap(),
            );
        }
    }
}

#[test]
fn seeded_grid_networks_keep_every_lane_finite_and_simple() {
    for seed in 0..16 {
        let mut random = crate::game::random::Random::seeded(seed);
        let positions = (0..25)
            .map(|index| {
                (
                    Entity::from_bits(index + 1),
                    Vec2::new(
                        (index % 5) as f32 * 90. - 180.,
                        (index / 5) as f32 * 90. - 180.,
                    ),
                )
            })
            .collect::<HashMap<_, _>>();
        let mut network = Network {
            unlocked: 7,
            ..default()
        };
        for route in &mut network.lines {
            while route.stops.len() < 4 {
                let station = Entity::from_bits(random.index(25) as u64 + 1);
                if !route.stops.contains(&station) {
                    route.stops.push(station);
                }
            }
            route.closed = seed % 3 == 0;
        }
        for (line, route) in network.lines.iter().enumerate() {
            let mut stops = route.stops.clone();
            if route.closed {
                stops.push(stops[0]);
            }
            for pair in stops.windows(2) {
                let path = path_for(&network, line, pair[0], pair[1], |entity| {
                    positions.get(&entity).copied()
                })
                .unwrap();
                assert_simple(&path);
                assert_eq!(path.points.first(), positions.get(&pair[0]));
                assert_eq!(path.points.last(), positions.get(&pair[1]));
            }
        }
    }
}

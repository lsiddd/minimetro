use super::*;
fn ids() -> [Entity; 5] {
    [1, 2, 3, 4, 5].map(Entity::from_bits)
}
fn point(path: &TrackPath, expected: Vec2) -> Vec2 {
    path.sample(path.project(expected).0).0
}
fn assert_simple(path: &TrackPath) {
    assert!(path.length().is_finite());
    assert!(path.points().iter().all(|point| point.is_finite()));
    for (index, a) in path.points().windows(2).enumerate() {
        for b in path.points().windows(2).skip(index + 2) {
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
        let distance = yellow.length() * step as f32 / 100.;
        assert!(
            yellow
                .sample(distance)
                .0
                .distance(reverse.sample(reverse.length() - distance).0)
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
        red.points(),
        TrackPath::between(positions[&a], positions[&c]).points()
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
    assert_ne!(shifted.points(), original.points());
    assert_eq!(
        path_for(&network, 0, a, c, |entity| positions.get(&entity).copied())
            .unwrap()
            .points(),
        original.points()
    );
    positions.insert(b, Vec2::new(-100., 60.));
    positions.insert(d, Vec2::new(300., 60.));
    assert_eq!(
        path_for(&preview, 0, a, c, |entity| positions.get(&entity).copied())
            .unwrap()
            .points(),
        original.points()
    );
}

#[test]
fn single_use_edit_layout_preserves_live_cache_and_partial_lanes() {
    let [a, b, c, d, _] = ids();
    let positions = HashMap::from([
        (a, Vec2::new(-300., 0.)),
        (b, Vec2::ZERO),
        (c, Vec2::new(300., 0.)),
        (d, Vec2::new(0., 180.)),
    ]);
    let mut network = Network::default();
    network.lines[0].stops = vec![a, c];
    network.lines[1].stops = vec![c, b, d];
    let preview = preview_layout(&network, &positions);
    assert!(network.track_cache.lock().unwrap().entries.is_empty());
    let cached = TrackLayout::new(&network, |id| positions.get(&id).copied());
    for (line, i, j) in [(0, a, c), (1, b, c), (1, b, d), (1, d, b)] {
        assert_eq!(
            preview.path_for(line, i, j).unwrap().points(),
            cached.path_for(line, i, j).unwrap().points(),
        );
    }
}

#[test]
fn a_layout_snapshot_survives_preview_eviction_and_preserves_directional_lengths() {
    let [a, b, c, _, _] = ids();
    let positions = HashMap::from([
        (a, Vec2::new(-240., -60.)),
        (b, Vec2::new(190., 180.)),
        (c, Vec2::new(350., 40.)),
    ]);
    let mut network = Network::default();
    network.lines[0].stops = vec![a, b];
    network.lines[1].stops = vec![a, b];
    let snapshot = TrackLayout::new(&network, |id| positions.get(&id).copied());
    let original = snapshot.path_for(0, a, b).unwrap();
    for offset in 1..=12 {
        let mut moved = positions.clone();
        moved.insert(b, positions[&b] + Vec2::new(offset as f32 * 10., 0.));
        path_for(&network, 0, a, b, |id| moved.get(&id).copied()).unwrap();
    }
    assert_eq!(
        snapshot.path_for(0, a, b).unwrap().points(),
        original.points()
    );
    for (from, to) in [(a, b), (b, a), (a, c), (c, a)] {
        assert_eq!(
            snapshot.length_for(0, from, to).unwrap().to_bits(),
            snapshot.path_for(0, from, to).unwrap().length().to_bits(),
        );
    }
    assert!(snapshot.length_for(0, a, Entity::from_bits(999)).is_none());
}

#[test]
fn shared_preview_cache_allows_concurrent_queries_and_unlocked_position_lookups() {
    let [a, b, _, _, _] = ids();
    let mut network = Network::default();
    network.lines[0].stops = vec![a, b];
    let position = |id| {
        // Callers may consult other shared data while resolving coordinates.
        assert!(network.track_cache.try_lock().is_ok());
        Some(if id == a {
            Vec2::ZERO
        } else {
            Vec2::new(300., 120.)
        })
    };
    let original = path_for(&network, 0, a, b, position).unwrap();
    assert_eq!(
        path_for(&network, 0, a, b, position).unwrap().points(),
        original.points()
    );
    let mut preview = network.clone();
    preview.lines[1].stops = vec![a, b];
    let preview_path = path_for(&preview, 0, a, b, position).unwrap();
    assert_ne!(preview_path.points(), original.points());
    let coordinates = |id| {
        Some(if id == a {
            Vec2::ZERO
        } else {
            Vec2::new(300., 120.)
        })
    };
    std::thread::scope(|scope| {
        for (map, expected) in [(&network, &original), (&preview, &preview_path)] {
            scope.spawn(move || {
                for _ in 0..100 {
                    assert_eq!(
                        path_for(map, 0, a, b, coordinates).unwrap().points(),
                        expected.points()
                    );
                }
            });
        }
    });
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
                assert_eq!(path.points().first(), positions.get(&pair[0]));
                assert_eq!(path.points().last(), positions.get(&pair[1]));
            }
        }
    }
}

#[test]
fn incremental_edits_match_rebuilt_geometry_with_reversals_and_partial_overlaps() {
    use crate::game::{
        network::Line,
        terrain::{RouteEdits, valid_route_tunnel_count},
    };
    let stations: Vec<_> = (1..=12).map(Entity::from_bits).collect();
    let positions: HashMap<_, _> = stations
        .iter()
        .enumerate()
        .map(|(i, &station)| {
            (
                station,
                Vec2::new((i % 4) as f32 * 90. - 135., (i / 4) as f32 * 80. - 80.),
            )
        })
        .collect();
    let mut network = Network::default();
    for (line, indices) in
        network
            .lines
            .iter_mut()
            .zip([[0, 3, 7, 11, 9], [3, 2, 1, 4, 8], [11, 3, 0, 8, 9]])
    {
        line.stops = indices.map(|i| stations[i]).to_vec();
    }
    // An asymmetric predicate checks that path direction is part of the cache key.
    let wet = |p: &TrackPath| p.points()[0].y < 0. || p.points().iter().any(|p| p.x > 128.);
    let mut batch = RouteEdits::new(&network, &positions, wet).unwrap();
    for n in 0..256 {
        let index = n % 3;
        let mut stops = network.lines[index].stops.clone();
        stops.remove(n % 5);
        let extra = stations[(n / 3) % 12];
        if !stops.contains(&extra) {
            stops.insert((n / 5) % 5, extra);
        }
        if n % 2 == 0 {
            stops.reverse();
        }
        let line = Line {
            stops,
            closed: n % 4 < 2,
        };
        let mut proposed = network.clone();
        proposed.lines[index] = line.clone();
        assert_eq!(
            batch.tunnel_count(index, &line),
            valid_route_tunnel_count(&proposed, index, &positions, wet),
            "edit {n}"
        );
    }
}

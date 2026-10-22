//! Compact daily graphs on the session result screen.
use super::*;
use crate::game::statistics::SessionHistory;
fn bar(
    parent: &mut ChildSpawnerCommands,
    assets: &UiAssets,
    x: f32,
    y: f32,
    width: f32,
    height: f32,
) {
    parent
        .spawn((
            Transform::from_xyz(x, y, 46.),
            Visibility::default(),
            LayoutAnchor::Fixed(Vec2::new(x, y)),
        ))
        .with_children(|p| {
            p.spawn((
                Mesh2d(assets.square.clone()),
                MeshMaterial2d(assets.ink.clone()),
                Transform::from_scale(Vec3::new(width, height, 1.)),
            ));
        });
}
pub(super) fn summary(
    parent: &mut ChildSpawnerCommands,
    assets: &UiAssets,
    history: &SessionHistory,
    trip_metric: crate::game::statistics::GraphMetric,
) {
    let start = history.days.len().saturating_sub(20);
    label(
        parent,
        "EVOLUÇÃO DA REDE",
        20.,
        INK,
        LayoutAnchor::Fixed(Vec2::new(220., 150.)),
    );
    for (metric, bottom, caption) in [
        (0, 40., "TRANSPORTADOS POR DIA"),
        (1, -65., "ESPERANDO AO FINAL DO DIA"),
        (2, -170., "DISTÂNCIA MÉDIA DE VIAGEM"),
    ] {
        let values = (start..history.days.len())
            .map(|index| match metric {
                0 => history.daily_deliveries(index) as f64,
                1 => history.days[index].waiting as f64,
                _ => history.value(index, trip_metric),
            })
            .collect::<Vec<_>>();
        let maximum = values.iter().copied().fold(0., f64::max);
        let title = if metric == 2 {
            if matches!(
                trip_metric,
                crate::game::statistics::GraphMetric::Stations
                    | crate::game::statistics::GraphMetric::DailyTrips
                    | crate::game::statistics::GraphMetric::TotalTrips
                    | crate::game::statistics::GraphMetric::Capacity
                    | crate::game::statistics::GraphMetric::UsedCapacity
            ) {
                format!(
                    "{} · {:.0}",
                    trip_metric.label(),
                    values.last().copied().unwrap_or(0.)
                )
            } else {
                trip_metric.label().to_owned()
            }
        } else {
            format!("{caption} · máximo {maximum:.0}")
        };
        if metric == 2 {
            button(
                parent,
                assets,
                &title,
                SessionAction::NextStatistic,
                LayoutAnchor::Fixed(Vec2::new(220., bottom + 65.)),
                Vec2::new(280., 26.),
            );
        } else {
            label(
                parent,
                title,
                12.,
                MUTED,
                LayoutAnchor::Fixed(Vec2::new(220., bottom + 65.)),
            );
        }
        bar(parent, assets, 220., bottom, 280., 1.);
        let step = 280. / values.len().max(1) as f32;
        for (index, value) in values.into_iter().enumerate() {
            if value <= 0. {
                continue;
            }
            let height = (45. * value / maximum.max(f64::EPSILON)) as f32;
            bar(
                parent,
                assets,
                80. + step * (index as f32 + 0.5),
                bottom + height * 0.5,
                (step * 0.65).min(20.),
                height,
            );
        }
    }
    let span = history
        .days
        .get(start)
        .zip(history.days.last())
        .map_or(String::from("Sem dados"), |(first, last)| {
            format!("Dias {}–{} · último dia parcial", first.day, last.day)
        });
    label(
        parent,
        span,
        12.,
        MUTED,
        LayoutAnchor::Fixed(Vec2::new(220., -190.)),
    );
    if let Some(last) = history.days.last() {
        label(
            parent,
            format!(
                "{} estações · {} esperando · {} a bordo",
                last.stations, last.waiting, last.riding
            ),
            13.,
            INK,
            LayoutAnchor::Fixed(Vec2::new(220., -225.)),
        );
    }
    label(
        parent,
        format!("Maior fila em uma estação: {}", history.peak_station_queue),
        13.,
        MUTED,
        LayoutAnchor::Fixed(Vec2::new(220., -250.)),
    );
}

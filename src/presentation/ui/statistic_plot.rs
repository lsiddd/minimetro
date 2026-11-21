//! Comparative normalized series for the paused statistics screen.
use super::*;
use crate::application::settings::Language;
use crate::{
    application::statistics::StatisticsView,
    game::statistics::{GraphMetric, SessionHistory},
};

fn metric_label(metric: GraphMetric, language: Language) -> &'static str {
    let english = match metric {
        GraphMetric::Distance => "AVERAGE TRIP DISTANCE",
        GraphMetric::Waiting => "AVERAGE WAIT",
        GraphMetric::Transfers => "TRANSFERS PER TRIP",
        GraphMetric::Stations => "STATIONS",
        GraphMetric::TotalTrips => "TOTAL TRIPS",
        GraphMetric::TrackLength => "TRACK LENGTH",
        GraphMetric::Capacity => "TOTAL CAPACITY",
        GraphMetric::UsedCapacity => "OCCUPIED CAPACITY",
        GraphMetric::DailyTrips => "TRIPS PER DAY",
    };
    language.text(metric.label(), english)
}

fn paint(assets: &UiAssets, metric: GraphMetric) -> &Handle<ColorMaterial> {
    let colours = &assets.previews[1].colors; // London/reference analysis colours.
    match metric {
        GraphMetric::Distance => &colours[0],
        GraphMetric::Waiting => &colours[4],
        GraphMetric::Transfers => &colours[5],
        GraphMetric::Stations => &colours[2],
        GraphMetric::TotalTrips => &colours[1],
        GraphMetric::TrackLength => &colours[6],
        GraphMetric::Capacity => &colours[3],
        GraphMetric::UsedCapacity => &assets.ink,
        GraphMetric::DailyTrips => &assets.muted,
    }
}
fn line(
    p: &mut ChildSpawnerCommands,
    assets: &UiAssets,
    material: &Handle<ColorMaterial>,
    a: Vec2,
    b: Vec2,
    width: f32,
) {
    let delta = b - a;
    if delta.length_squared() < 0.00001 {
        return;
    }
    p.spawn((
        Mesh2d(assets.square.clone()),
        MeshMaterial2d(material.clone()),
        Transform::from_translation(((a + b) * 0.5).extend(0.1))
            .with_rotation(Quat::from_rotation_z(delta.y.atan2(delta.x)))
            .with_scale(Vec3::new(delta.length(), width, 1.)),
    ));
}
pub(super) fn draw(
    parent: &mut ChildSpawnerCommands,
    assets: &UiAssets,
    history: &SessionHistory,
    view: &StatisticsView,
    language: Language,
) {
    label(
        parent,
        language.text("DADOS DA REDE", "NETWORK STATISTICS"),
        28.,
        INK,
        LayoutAnchor::Fixed(Vec2::new(0., 235.)),
    );
    for metric in GraphMetric::ALL {
        let y = 154. - metric.index() as f32 * 34.;
        let enabled = view.enabled[metric.index()];
        parent
            .spawn((
                UiButton {
                    action: SessionAction::ToggleStatistic(metric),
                    size: Vec2::new(260., 34.),
                },
                LayoutAnchor::Fixed(Vec2::new(-290., y)),
                Transform::from_xyz(-290., y, 52.),
                Visibility::default(),
            ))
            .with_children(|p| {
                p.spawn((
                    ButtonFill,
                    Mesh2d(assets.square.clone()),
                    MeshMaterial2d(assets.background.clone()),
                    Transform::from_scale(Vec3::new(260., 34., 1.)),
                ));
                p.spawn((
                    Text2d::new(metric_label(metric, language)),
                    TextFont {
                        font_size: bevy::text::FontSize::Px(if metric == view.metric {
                            16.
                        } else {
                            14.
                        }),
                        ..default()
                    },
                    TextColor((if enabled { INK } else { MUTED }).day().with_alpha(0.)),
                    if enabled { INK } else { MUTED },
                    FadeText,
                    Transform::from_xyz(-15., 0., 0.2),
                ));
                p.spawn((
                    Mesh2d(assets.circle.clone()),
                    MeshMaterial2d(if enabled {
                        paint(assets, metric).clone()
                    } else {
                        assets.muted.clone()
                    }),
                    Transform::from_xyz(112., 0., 0.3).with_scale(Vec3::new(
                        if metric == view.metric { 8. } else { 6. },
                        if metric == view.metric { 8. } else { 6. },
                        1.,
                    )),
                ));
            });
    }
    parent
        .spawn((
            LayoutAnchor::Fixed(Vec2::ZERO),
            Transform::from_xyz(0., 0., 46.),
            Visibility::default(),
        ))
        .with_children(|p| {
            line(
                p,
                assets,
                &assets.ink,
                Vec2::new(-130., -160.),
                Vec2::new(-130., 160.),
                1.,
            );
            line(
                p,
                assets,
                &assets.ink,
                Vec2::new(-130., -160.),
                Vec2::new(390., -160.),
                1.,
            );
            for metric in GraphMetric::ALL {
                if !view.enabled[metric.index()] {
                    continue;
                }
                let values = (0..history.days.len())
                    .map(|index| history.value(index, metric))
                    .collect::<Vec<_>>();
                let min = values.iter().copied().fold(f64::INFINITY, f64::min);
                let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let points = values
                    .iter()
                    .enumerate()
                    .map(|(index, value)| {
                        Vec2::new(
                            -130.
                                + 520. * index as f32
                                    / (values.len().saturating_sub(1).max(1)) as f32,
                            -160. + (320. * (value - min) / (max - min).max(f64::EPSILON)) as f32,
                        )
                    })
                    .collect::<Vec<_>>();
                for pair in points.windows(2) {
                    line(p, assets, paint(assets, metric), pair[0], pair[1], 3.);
                }
                for point in &points {
                    let radius = if metric == view.metric { 4. } else { 1.5 };
                    p.spawn((
                        Mesh2d(assets.circle.clone()),
                        MeshMaterial2d(paint(assets, metric).clone()),
                        Transform::from_translation(point.extend(0.2))
                            .with_scale(Vec3::new(radius, radius, 1.)),
                    ));
                }
            }
        });
    if let Some(last) = history.days.last() {
        let value = history.value(history.days.len() - 1, view.metric);
        let number = match view.metric {
            GraphMetric::Waiting => format!("{value:.1} s"),
            GraphMetric::Transfers => format!("{value:.2}"),
            GraphMetric::Distance | GraphMetric::TrackLength => format!("{value:.1}"),
            _ => format!("{value:.0}"),
        };
        label(
            parent,
            format!("{} · {number}", metric_label(view.metric, language)),
            14.,
            INK,
            LayoutAnchor::Fixed(Vec2::new(130., 190.)),
        );
        label(
            parent,
            format!(
                "{} {}–{} · {}",
                language.text("Dias", "Days"),
                history.days[0].day,
                last.day,
                language.text(
                    "último dia parcial · escalas independentes",
                    "last day partial · independent scales"
                )
            ),
            12.,
            MUTED,
            LayoutAnchor::Fixed(Vec2::new(130., -195.)),
        );
    }
    if !view.enabled.iter().any(|enabled| *enabled) {
        label(
            parent,
            language.text("Selecione uma métrica", "Select a metric"),
            18.,
            MUTED,
            LayoutAnchor::Fixed(Vec2::new(130., 0.)),
        );
    }
    label(
        parent,
        language.text(
            "←/→ escolhem · Espaço inclui ou remove",
            "←/→ select · Space toggles the metric",
        ),
        12.,
        MUTED,
        LayoutAnchor::Fixed(Vec2::new(130., -230.)),
    );
    button(
        parent,
        assets,
        "ANTERIOR",
        SessionAction::PreviousStatistic,
        LayoutAnchor::Fixed(Vec2::new(-360., -185.)),
        Vec2::new(110., 34.),
    );
    button(
        parent,
        assets,
        "PRÓXIMA",
        SessionAction::NextStatistic,
        LayoutAnchor::Fixed(Vec2::new(-230., -185.)),
        Vec2::new(110., 34.),
    );
    button(
        parent,
        assets,
        "VOLTAR",
        SessionAction::CloseStatistics,
        LayoutAnchor::Fixed(Vec2::new(-290., -245.)),
        Vec2::new(180., 38.),
    );
}

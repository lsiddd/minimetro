//! Minimal vector/text interface. Buttons share the session action API with keys.
#[path = "city_preview.rs"]
mod city_preview;
#[path = "hud.rs"]
mod hud;
#[path = "statistic_plot.rs"]
mod statistic_plot;
#[path = "statistics_ui.rs"]
mod statistics_ui;
#[path = "stock_icons.rs"]
mod stock_icons;
use crate::{
    config,
    input::{MapInputSet, PointerState},
    passengers::PassengerStats,
    rendering::MapCamera,
    session::{SessionAction, SessionStatus},
    state::{GameClock, GameResult, GameState},
};
use bevy::prelude::*;

const INK: Color = Color::srgb(0.19, 0.21, 0.23);
const MUTED: Color = Color::srgb(0.49, 0.50, 0.49);
#[derive(Component)]
struct UiRoot;
#[derive(Component)]
pub struct UiButton {
    pub action: SessionAction,
    pub size: Vec2,
}
impl UiButton {
    pub fn contains(&self, transform: &GlobalTransform, point: Vec2) -> bool {
        contains_rect(transform, point, self.size)
    }
}
fn contains_rect(transform: &GlobalTransform, point: Vec2, size: Vec2) -> bool {
    let local = transform
        .affine()
        .inverse()
        .transform_point3(point.extend(transform.translation().z))
        .truncate()
        .abs();
    local.x <= size.x * 0.5 && local.y <= size.y * 0.5
}
#[derive(Component)]
pub(crate) struct UiHover {
    text: &'static str,
    size: Vec2,
}
impl UiHover {
    pub(crate) fn contains(&self, transform: &GlobalTransform, point: Vec2) -> bool {
        contains_rect(transform, point, self.size)
    }
}
#[derive(Resource, Default)]
struct HoverHint(Option<&'static str>);
#[derive(Component)]
struct ButtonFill;
#[derive(Component)]
struct FadeText;
#[derive(Component, Clone, Copy)]
enum LayoutAnchor {
    Fixed(Vec2),
    TopLeft(Vec2),
    TopRight(Vec2),
    Bottom(Vec2),
}
#[derive(Component)]
enum DynamicText {
    Score,
    Clock,
    Hint,
    Speed,
    Tunnels,
    Locomotives,
    Carriages,
    Interchanges,
    LineSlots,
    PhotoNotice,
}
#[derive(Component)]
struct ClockHand;
#[derive(Resource)]
struct UiAssets {
    square: Handle<Mesh>,
    circle: Handle<Mesh>,
    background: Handle<ColorMaterial>,
    hover: Handle<ColorMaterial>,
    muted: Handle<ColorMaterial>,
    ink: Handle<ColorMaterial>,
    veil: Handle<ColorMaterial>,
    previews: [city_preview::Preview; 3],
}

#[derive(Default)]
struct UiMemory {
    editor: Option<(crate::creative::EditorTool, crate::stations::Shape, bool)>,
    city: Option<crate::maps::CityMap>,
}

pub struct GameUiPlugin;
impl Plugin for GameUiPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<HoverHint>()
            .init_resource::<crate::palette::LineMaterials>()
            .init_resource::<crate::view::MapView>()
            .add_systems(Startup, setup_assets)
            .add_systems(
                PostUpdate,
                assign_layers.before(bevy::transform::TransformSystems::Propagate),
            )
            .add_systems(
                Update,
                (
                    build_ui,
                    layout_ui,
                    city_preview::animate,
                    update_text,
                    buttons,
                    fade_text,
                )
                    .chain()
                    .after(crate::view::ViewUpdate)
                    .after(crate::statistics::StatisticsSet)
                    .before(MapInputSet),
            );
    }
}
fn assign_layers(
    roots: Query<Entity, Added<UiRoot>>,
    children: Query<&Children>,
    mut commands: Commands,
) {
    for root in &roots {
        commands
            .entity(root)
            .insert(bevy::camera::visibility::RenderLayers::layer(1));
        for child in children.iter_descendants(root) {
            commands
                .entity(child)
                .insert(bevy::camera::visibility::RenderLayers::layer(1));
        }
    }
}
fn setup_assets(
    mut commands: Commands,
    mut line_materials: ResMut<crate::palette::LineMaterials>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    mut fonts: ResMut<Assets<Font>>,
) {
    // Embed a complete Latin font: the engine default subset omits Portuguese accents.
    fonts
        .insert(
            AssetId::default(),
            Font::from_bytes(include_bytes!("../assets/fonts/IBMPlexSans-Light.ttf").to_vec()),
        )
        .expect("Default font asset");
    let previews = city_preview::assets(&mut meshes, &mut materials, &mut line_materials);
    commands.insert_resource(UiAssets {
        previews,
        square: meshes.add(Rectangle::new(1.0, 1.0)),
        circle: meshes.add(Circle::new(1.0)),
        background: materials.add(config::BACKGROUND),
        hover: materials.add(Color::srgb(0.91, 0.89, 0.84)),
        muted: materials.add(MUTED),
        ink: materials.add(INK),
        veil: materials.add(config::BACKGROUND.with_alpha(0.96)),
    });
}
fn label(
    parent: &mut ChildSpawnerCommands,
    text: impl Into<String>,
    size: f32,
    color: Color,
    anchor: LayoutAnchor,
) -> Entity {
    parent
        .spawn((
            Text2d::new(text),
            TextFont {
                font_size: bevy::text::FontSize::Px(size),
                ..default()
            },
            TextColor(color.with_alpha(0.0)),
            Transform::from_xyz(0.0, 0.0, 51.0),
            anchor,
            FadeText,
        ))
        .id()
}
fn button(
    parent: &mut ChildSpawnerCommands,
    assets: &UiAssets,
    text: &str,
    action: SessionAction,
    anchor: LayoutAnchor,
    size: Vec2,
) {
    parent
        .spawn((
            UiButton { action, size },
            anchor,
            Transform::from_xyz(0.0, 0.0, 52.0),
            Visibility::default(),
        ))
        .with_children(|p| {
            p.spawn((
                ButtonFill,
                Mesh2d(assets.square.clone()),
                MeshMaterial2d(assets.background.clone()),
                Transform::from_scale(size.extend(1.0)),
            ));
            p.spawn((
                Mesh2d(assets.square.clone()),
                MeshMaterial2d(assets.ink.clone()),
                Transform::from_xyz(0.0, -size.y * 0.5, 0.1)
                    .with_scale(Vec3::new(size.x, 1.0, 1.0)),
            ));
            if stock_icons::hint(action).is_some() {
                stock_icons::draw(p, assets, action);
                return;
            }
            p.spawn((
                Text2d::new(text),
                TextFont {
                    font_size: bevy::text::FontSize::Px(if size.x < 60.0 { 13.0 } else { 16.0 }),
                    ..default()
                },
                TextColor(INK.with_alpha(0.0)),
                Transform::from_xyz(0.0, 0.0, 0.2),
                FadeText,
            ));
        });
}
type UiContext<'w> = (
    Res<'w, SessionStatus>,
    Res<'w, crate::progression::WeeklyProgress>,
    Res<'w, crate::maps::MapSelection>,
    Res<'w, crate::modes::ModeSelection>,
    Res<'w, crate::creative::CreativeEditor>,
    Res<'w, crate::passengers::PassengerDemand>,
    Res<'w, crate::audio::AudioSettings>,
    Res<'w, crate::appearance::Appearance>,
    Res<'w, crate::guide::Guide>,
    Res<'w, crate::records::Records>,
    Res<'w, crate::statistics::SessionHistory>,
    Res<'w, crate::statistics::StatisticsView>,
);
fn build_ui(
    mut commands: Commands,
    state: Res<State<GameState>>,
    status: UiContext,
    result: Res<GameResult>,
    assets: Res<UiAssets>,
    old: Query<Entity, With<UiRoot>>,
    mut memory: Local<UiMemory>,
) {
    let (
        status,
        weekly,
        maps,
        modes,
        editor,
        demand,
        audio,
        appearance,
        guide,
        records,
        history,
        statistics_view,
    ) = status;
    let settings = (editor.tool, editor.shape, demand.enabled);
    let editor_changed =
        modes.active == crate::modes::GameMode::Creative && memory.editor != Some(settings);
    memory.editor = Some(settings);
    let slide = if *state.get() == GameState::Menu
        && !state.is_changed()
        && memory.city.is_some_and(|city| city != maps.selected)
    {
        if memory.city.unwrap().next() == maps.selected {
            1.
        } else {
            -1.
        }
    } else {
        0.
    };
    memory.city = Some(maps.selected);
    if !state.is_changed()
        && !maps.is_changed()
        && !modes.is_changed()
        && !audio.is_changed()
        && !appearance.is_changed()
        && !guide.is_changed()
        && !statistics_view.is_changed()
        && !(records.is_changed() && matches!(state.get(), GameState::Menu | GameState::GameOver))
        && !editor_changed
        && !old.is_empty()
    {
        return;
    }
    for e in &old {
        commands.entity(e).despawn();
    }
    if *state.get() == GameState::Photo {
        return;
    }
    commands
        .spawn((UiRoot, Transform::default(), Visibility::default()))
        .with_children(|p| {
            if *state.get() != GameState::Playing {
                button(
                    p,
                    &assets,
                    if audio.enabled { "SOM" } else { "MUDO" },
                    SessionAction::ToggleAudio,
                    LayoutAnchor::TopRight(Vec2::new(-35., -100.)),
                    Vec2::new(46., 36.),
                );
                button(
                    p,
                    &assets,
                    if appearance.night { "DIA" } else { "NOITE" },
                    SessionAction::ToggleNight,
                    LayoutAnchor::TopRight(Vec2::new(-35., -145.)),
                    Vec2::new(46., 36.),
                );
                button(
                    p,
                    &assets,
                    if appearance.alternative_lines {
                        "CORES II"
                    } else {
                        "CORES I"
                    },
                    SessionAction::ToggleLineColors,
                    LayoutAnchor::TopRight(Vec2::new(-42., -235.)),
                    Vec2::new(64., 36.),
                );
                if weekly.offers.is_none()
                    && !matches!(state.get(), GameState::Guide | GameState::Statistics)
                {
                    button(
                        p,
                        &assets,
                        "GUIA",
                        SessionAction::OpenGuide,
                        LayoutAnchor::TopRight(Vec2::new(-35., -190.)),
                        Vec2::new(46., 36.),
                    );
                }
                if matches!(
                    state.get(),
                    GameState::Playing | GameState::Paused | GameState::GameOver
                ) {
                    button(
                        p,
                        &assets,
                        "FOTO",
                        SessionAction::TakePhoto,
                        LayoutAnchor::TopRight(Vec2::new(-35., -280.)),
                        Vec2::new(46., 36.),
                    );
                    button(
                        p,
                        &assets,
                        "GIF",
                        SessionAction::ExportTimelapse,
                        LayoutAnchor::TopRight(Vec2::new(-35., -370.)),
                        Vec2::new(46., 36.),
                    );
                }
                if status.started
                    && weekly.offers.is_none()
                    && matches!(
                        state.get(),
                        GameState::Playing | GameState::Paused | GameState::GameOver
                    )
                {
                    button(
                        p,
                        &assets,
                        "DADOS",
                        SessionAction::OpenStatistics,
                        LayoutAnchor::TopRight(Vec2::new(-35., -325.)),
                        Vec2::new(56., 36.),
                    );
                }
            }
            if !matches!(state.get(), GameState::Playing | GameState::Paused) {
                let notice = label(p, "", 12., MUTED, LayoutAnchor::Bottom(Vec2::new(0., 38.)));
                p.commands().entity(notice).insert(DynamicText::PhotoNotice);
            }
            match state.get() {
                GameState::Photo => {}
                GameState::Statistics => {
                    p.spawn((
                        Mesh2d(assets.square.clone()),
                        MeshMaterial2d(assets.veil.clone()),
                        Transform::from_xyz(0., 0., 40.).with_scale(Vec3::new(10000., 10000., 1.)),
                    ));
                    statistic_plot::draw(p, &assets, &history, &statistics_view);
                }
                GameState::Guide => {
                    p.spawn((
                        Mesh2d(assets.square.clone()),
                        MeshMaterial2d(assets.veil.clone()),
                        Transform::from_xyz(0., 0., 40.).with_scale(Vec3::new(10000., 10000., 1.)),
                    ));
                    let (title, body) = crate::guide::PAGES[guide.page];
                    label(
                        p,
                        format!("GUIA  {} / {}", guide.page + 1, crate::guide::PAGES.len()),
                        16.,
                        MUTED,
                        LayoutAnchor::Fixed(Vec2::new(0., 190.)),
                    );
                    label(p, title, 34., INK, LayoutAnchor::Fixed(Vec2::new(0., 125.)));
                    label(p, body, 20., INK, LayoutAnchor::Fixed(Vec2::new(0., 15.)));
                    if guide.page > 0 {
                        button(
                            p,
                            &assets,
                            "ANTERIOR",
                            SessionAction::GuidePage(false),
                            LayoutAnchor::Fixed(Vec2::new(-180., -140.)),
                            Vec2::new(145., 40.),
                        );
                    }
                    if guide.page + 1 < crate::guide::PAGES.len() {
                        button(
                            p,
                            &assets,
                            "PRÓXIMA",
                            SessionAction::GuidePage(true),
                            LayoutAnchor::Fixed(Vec2::new(180., -140.)),
                            Vec2::new(145., 40.),
                        );
                    }
                    button(
                        p,
                        &assets,
                        "VOLTAR",
                        SessionAction::CloseGuide,
                        LayoutAnchor::Fixed(Vec2::new(0., -215.)),
                        Vec2::new(145., 40.),
                    );
                }
                GameState::Menu => {
                    p.spawn((
                        Mesh2d(assets.square.clone()),
                        MeshMaterial2d(assets.background.clone()),
                        Transform::from_xyz(0.0, 0.0, 40.0)
                            .with_scale(Vec3::new(10000.0, 10000.0, 1.0)),
                    ));
                    city_preview::draw(p, &assets, maps.selected, slide);
                    let preview = &assets.previews[crate::maps::CityMap::ALL
                        .iter()
                        .position(|city| *city == maps.selected)
                        .unwrap()];
                    p.spawn((
                        LayoutAnchor::Fixed(Vec2::new(0., 225.)),
                        Transform::from_xyz(0., 225., 0.),
                        Visibility::default(),
                    ))
                    .with_children(|p| {
                        for i in 0..3 {
                            let x = (i as f32 - 1.0) * 66.0;
                            p.spawn((
                                Mesh2d(assets.square.clone()),
                                MeshMaterial2d(preview.colors[i].clone()),
                                Transform::from_xyz(x, 0.0, 50.0)
                                    .with_scale(Vec3::new(54.0, 5.0, 1.0)),
                            ));
                            for dx in [-25.0, 25.0] {
                                p.spawn((
                                    Mesh2d(assets.circle.clone()),
                                    MeshMaterial2d(preview.colors[i].clone()),
                                    Transform::from_xyz(x + dx, 0.0, 50.1)
                                        .with_scale(Vec3::new(6.0, 6.0, 1.0)),
                                ));
                            }
                        }
                    });
                    label(
                        p,
                        "mini metro",
                        78.0,
                        INK,
                        LayoutAnchor::Fixed(Vec2::new(0.0, 125.0)),
                    );
                    label(
                        p,
                        "Desenhe linhas. Conecte a cidade.",
                        18.0,
                        MUTED,
                        LayoutAnchor::Fixed(Vec2::new(0.0, 65.0)),
                    );
                    button(
                        p,
                        &assets,
                        modes.selected.name(),
                        SessionAction::NextMode,
                        LayoutAnchor::Fixed(Vec2::new(0.0, 30.0)),
                        Vec2::new(210.0, 28.0),
                    );
                    button(
                        p,
                        &assets,
                        maps.selected.name(),
                        SessionAction::NextMap,
                        LayoutAnchor::Fixed(Vec2::new(0.0, -10.0)),
                        Vec2::new(260.0, 32.0),
                    );
                    if let Some(best) = records.best(maps.selected, modes.selected) {
                        label(
                            p,
                            format!("RECORDE PESSOAL  {best}"),
                            13.,
                            MUTED,
                            LayoutAnchor::Fixed(Vec2::new(0., -270.)),
                        );
                    }
                    let resume = status.started && result.station.is_none();
                    button(
                        p,
                        &assets,
                        if resume { "CONTINUAR" } else { "JOGAR" },
                        if resume {
                            SessionAction::Resume
                        } else {
                            SessionAction::NewGame
                        },
                        LayoutAnchor::Fixed(Vec2::new(0.0, -65.0)),
                        Vec2::new(210.0, 46.0),
                    );
                    if resume {
                        button(
                            p,
                            &assets,
                            "NOVO JOGO",
                            SessionAction::NewGame,
                            LayoutAnchor::Fixed(Vec2::new(0.0, -125.0)),
                            Vec2::new(210.0, 40.0),
                        );
                    }
                    label(
                        p,
                        if modes.selected == crate::modes::GameMode::Creative {
                            format!(
                                "Estações: {} passageiros · Recursos ilimitados",
                                maps.selected.rules().station_capacity
                            )
                        } else {
                            maps.selected.rules().description()
                        },
                        12.0,
                        MUTED,
                        LayoutAnchor::Fixed(Vec2::new(0., -170.)),
                    );
                    label(
                        p,
                        "Leve cada passageiro até uma estação do mesmo formato.",
                        14.0,
                        MUTED,
                        LayoutAnchor::Fixed(Vec2::new(0.0, -200.0)),
                    );
                    label(
                        p,
                        "Arraste entre estações para criar sua primeira linha.",
                        14.0,
                        MUTED,
                        LayoutAnchor::Fixed(Vec2::new(0.0, -225.0)),
                    );
                }
                GameState::Upgrade => {
                    p.spawn((
                        Mesh2d(assets.square.clone()),
                        MeshMaterial2d(assets.veil.clone()),
                        Transform::from_xyz(0.0, 0.0, 40.0)
                            .with_scale(Vec3::new(10000.0, 10000.0, 1.0)),
                    ));
                    label(
                        p,
                        if modes.active == crate::modes::GameMode::Endless {
                            "MELHORIA DE EFICIÊNCIA".into()
                        } else {
                            format!("SEMANA {}", weekly.week)
                        },
                        15.0,
                        MUTED,
                        LayoutAnchor::Fixed(Vec2::new(0.0, 200.0)),
                    );
                    label(
                        p,
                        "A cidade está crescendo",
                        40.0,
                        INK,
                        LayoutAnchor::Fixed(Vec2::new(0.0, 130.0)),
                    );
                    label(
                        p,
                        "Você recebeu uma locomotiva. Escolha uma melhoria.",
                        17.0,
                        MUTED,
                        LayoutAnchor::Fixed(Vec2::new(0.0, 65.0)),
                    );
                    if let Some(offers) = weekly.offers {
                        for (i, upgrade) in offers.into_iter().enumerate() {
                            let x = if i == 0 { -190.0 } else { 190.0 };
                            button(
                                p,
                                &assets,
                                upgrade.title(),
                                SessionAction::ChooseUpgrade(i),
                                LayoutAnchor::Fixed(Vec2::new(x, -30.0)),
                                Vec2::new(230.0, 50.0),
                            );
                            label(
                                p,
                                upgrade.description(),
                                13.0,
                                MUTED,
                                LayoutAnchor::Fixed(Vec2::new(x, -95.0)),
                            );
                        }
                    }
                    label(
                        p,
                        "1 ou 2 para escolher",
                        13.0,
                        MUTED,
                        LayoutAnchor::Fixed(Vec2::new(0.0, -195.0)),
                    );
                }
                GameState::GameOver => {
                    statistics_ui::summary(p, &assets, &history, statistics_view.metric);
                    p.spawn((
                        Mesh2d(assets.square.clone()),
                        MeshMaterial2d(assets.veil.clone()),
                        Transform::from_xyz(0.0, 0.0, 40.0)
                            .with_scale(Vec3::new(10000.0, 10000.0, 1.0)),
                    ));
                    label(
                        p,
                        "A cidade parou",
                        36.0,
                        INK,
                        LayoutAnchor::Fixed(Vec2::new(-190.0, 150.0)),
                    );
                    label(
                        p,
                        result.delivered.to_string(),
                        86.0,
                        INK,
                        LayoutAnchor::Fixed(Vec2::new(-190.0, 65.0)),
                    );
                    label(
                        p,
                        "passageiros transportados",
                        17.0,
                        MUTED,
                        LayoutAnchor::Fixed(Vec2::new(-190.0, 5.0)),
                    );
                    label(
                        p,
                        format!(
                            "{} {} · uma estação ficou superlotada",
                            result.days,
                            if result.days == 1 { "dia" } else { "dias" }
                        ),
                        14.0,
                        MUTED,
                        LayoutAnchor::Fixed(Vec2::new(-190.0, -30.0)),
                    );
                    if let Some(best) = records.best(maps.active, modes.active) {
                        label(
                            p,
                            format!("RECORDE PESSOAL  {best}"),
                            13.,
                            MUTED,
                            LayoutAnchor::Fixed(Vec2::new(-190., -65.)),
                        );
                    }
                    button(
                        p,
                        &assets,
                        "TENTAR NOVAMENTE",
                        SessionAction::NewGame,
                        LayoutAnchor::Fixed(Vec2::new(-190.0, -110.0)),
                        Vec2::new(230.0, 46.0),
                    );
                    button(
                        p,
                        &assets,
                        "CONTINUAR NO INFINITO",
                        SessionAction::ContinueEndless,
                        LayoutAnchor::Fixed(Vec2::new(-190.0, -170.0)),
                        Vec2::new(260.0, 40.0),
                    );
                    button(
                        p,
                        &assets,
                        "MENU PRINCIPAL",
                        SessionAction::Menu,
                        LayoutAnchor::Fixed(Vec2::new(-190.0, -225.0)),
                        Vec2::new(230.0, 40.0),
                    );
                }
                GameState::Playing | GameState::Paused => {
                    if modes.active == crate::modes::GameMode::Creative {
                        button(
                            p,
                            &assets,
                            &format!("EDITOR: {}", editor.tool.name()),
                            SessionAction::CreativeTool,
                            LayoutAnchor::Fixed(Vec2::new(-190., 270.)),
                            Vec2::new(180., 30.),
                        );
                        button(
                            p,
                            &assets,
                            crate::creative::shape_name(editor.shape),
                            SessionAction::CreativeShape,
                            LayoutAnchor::Fixed(Vec2::new(0., 270.)),
                            Vec2::new(170., 30.),
                        );
                        button(
                            p,
                            &assets,
                            if demand.enabled {
                                "DEMANDA: SIM"
                            } else {
                                "DEMANDA: NÃO"
                            },
                            SessionAction::CreativeDemand,
                            LayoutAnchor::Fixed(Vec2::new(190., 270.)),
                            Vec2::new(170., 30.),
                        );
                    }
                    hud::draw(p, &assets, *state.get() == GameState::Paused, modes.active);
                    let hint = label(
                        p,
                        "",
                        12.0,
                        MUTED,
                        LayoutAnchor::Bottom(Vec2::new(0.0, 38.0)),
                    );
                    p.commands().entity(hint).insert(DynamicText::Hint);
                }
            }
        });
}
fn layout_ui(
    camera: Single<(&Camera, &GlobalTransform), With<MapCamera>>,
    mut elements: Query<(&LayoutAnchor, &mut Transform)>,
    mut roots: Query<&mut Transform, (With<UiRoot>, Without<LayoutAnchor>)>,
    view: Res<crate::view::MapView>,
    state: Res<State<GameState>>,
) {
    let (camera, global) = *camera;
    let Some(size) = camera.logical_viewport_size() else {
        return;
    };
    let (Ok(tl), Ok(br)) = (
        camera.viewport_to_world_2d(global, Vec2::ZERO),
        camera.viewport_to_world_2d(global, size),
    ) else {
        return;
    };
    let (tl, br) = (view.to_ui(tl), view.to_ui(br));
    for mut root in &mut roots {
        root.scale = Vec3::new(view.scale, view.scale, 1.);
    }
    // The reference pages share a centred design canvas. Scale that canvas only;
    // edge-anchored sound and appearance buttons retain their normal hit area.
    let guide_scale = if matches!(
        state.get(),
        GameState::Menu | GameState::Guide | GameState::GameOver | GameState::Statistics
    ) {
        let (width, height) = match state.get() {
            GameState::Menu => (1000., 660.),
            GameState::Guide => (760., 540.),
            _ => (880., 540.),
        };
        ((size.x - 48.) / width)
            .min((size.y - 48.) / height)
            .clamp(0.1, 1.)
            * (br.x - tl.x)
            / size.x
    } else {
        1.
    };
    for (anchor, mut transform) in &mut elements {
        let scale = if matches!(anchor, LayoutAnchor::Fixed(_)) {
            guide_scale
        } else {
            1.
        };
        transform.scale = Vec3::new(scale, scale, 1.);
        let p = match *anchor {
            LayoutAnchor::Fixed(p) => p * scale,
            LayoutAnchor::TopLeft(p) => tl + p,
            LayoutAnchor::TopRight(p) => Vec2::new(br.x, tl.y) + p,
            LayoutAnchor::Bottom(p) => Vec2::new((tl.x + br.x) * 0.5, br.y) + p,
        };
        transform.translation.x = p.x;
        transform.translation.y = p.y;
    }
}
type HudState<'w> = (
    Res<'w, PointerState>,
    Res<'w, crate::terrain::TunnelUsage>,
    Res<'w, crate::fleet::FleetUsage>,
    Res<'w, crate::interchanges::InterchangeUsage>,
    Res<'w, crate::vehicle_input::VehicleDragState>,
    Res<'w, crate::modes::ModeSelection>,
    Res<'w, crate::modes::Efficiency>,
    Res<'w, crate::creative::CreativeEditor>,
    Res<'w, crate::network::Network>,
    Res<'w, HoverHint>,
    Res<'w, crate::photo::Photo>,
);
fn update_text(
    stats: Res<PassengerStats>,
    clock: Res<GameClock>,
    state: Res<State<GameState>>,
    time: Res<Time<Virtual>>,
    pointer: HudState,
    mut labels: Query<(&DynamicText, &mut Text2d)>,
    mut hands: Query<&mut Transform, With<ClockHand>>,
) {
    for (kind, mut text) in &mut labels {
        let value = match kind {
            DynamicText::PhotoNotice => pointer.10.notice.clone().unwrap_or_default(),
            DynamicText::LineSlots => {
                if pointer.5.active == crate::modes::GameMode::Creative
                    || (*state.get() != GameState::Paused
                        && !pointer.0.highlight_line
                        && pointer.4.drag.is_none())
                {
                    String::new()
                } else {
                    format!(
                        "Linha {}: {}/{} locomotivas",
                        pointer.8.selected + 1,
                        pointer.2.line_load.0[pointer.8.selected],
                        crate::allocation::MAX_TRAINS_PER_LINE
                    )
                }
            }
            DynamicText::Locomotives
            | DynamicText::Carriages
            | DynamicText::Tunnels
            | DynamicText::Interchanges
                if pointer.5.active == crate::modes::GameMode::Creative =>
            {
                "∞".into()
            }
            DynamicText::Locomotives => pointer.2.locomotives_free.to_string(),
            DynamicText::Carriages => pointer.2.carriages_free.to_string(),
            DynamicText::Tunnels => pointer.1.available.to_string(),
            DynamicText::Interchanges => pointer.3.free.to_string(),
            DynamicText::Score => {
                if pointer.5.active == crate::modes::GameMode::Endless {
                    format!("{:.1}", pointer.6.per_day())
                } else {
                    stats.delivered.to_string()
                }
            }
            DynamicText::Clock => clock.weekday().into(),
            DynamicText::Speed => {
                if time.relative_speed() > 1.0 {
                    "2×".into()
                } else {
                    "1×".into()
                }
            }
            DynamicText::Hint => {
                if let Some(notice) = &pointer.10.notice {
                    notice.clone()
                } else if let Some(hint) = pointer.9.0 {
                    hint.into()
                } else if pointer.5.active == crate::modes::GameMode::Creative
                    && !pointer.7.displaced.is_empty()
                {
                    format!(
                        "{} passageiros aguardam uma estação · Use EDITOR: ADICIONAR para restaurar a fila",
                        pointer.7.displaced.len()
                    )
                } else if pointer.5.active == crate::modes::GameMode::Creative
                    && pointer.7.tool != crate::creative::EditorTool::Routes
                {
                    if pointer.7.notice.is_empty() {
                        format!(
                            "Criativo · {}: clique no mapa ou numa estação · Esc volta às rotas",
                            pointer.7.tool.name()
                        )
                    } else {
                        pointer.7.notice.clone()
                    }
                } else if let Some(drag) = pointer.4.drag {
                    if drag.target.is_some() {
                        if matches!(
                            drag.source,
                            crate::vehicle_input::VehicleSource::StockLocomotive
                                | crate::vehicle_input::VehicleSource::Locomotive(_)
                        ) {
                            "Solte para alocar ou redistribuir · Shift inverte o sentido · Esc cancela".into()
                        } else {
                            "Solte para acoplar ou redistribuir o vagão · Esc cancela".into()
                        }
                    } else {
                        "Arraste até uma linha, trem ou estoque · Esc cancela".into()
                    }
                } else if pointer.2.pending_transfers > 0 {
                    "Redistribuição agendada: aguardando desembarque na próxima estação".into()
                } else if pointer.0.tool == crate::input::MapTool::Interchange {
                    "Solte sobre uma estação para criar uma integração · Esc cancela".into()
                } else if let Some(error) = pointer.0.error {
                    format!(
                        "Túneis insuficientes: {} necessários, {} disponíveis no total",
                        error.required, error.total
                    )
                } else if pointer
                    .0
                    .draft
                    .as_ref()
                    .is_some_and(|draft| draft.insertion_gap().is_some())
                {
                    "Inclua estações no trecho · Volte para desfazer · Solte para confirmar · Esc cancela".into()
                } else if *state.get() == GameState::Paused {
                    "Edite sua rede com calma · Espaço para continuar".into()
                } else if pointer.0.draft.is_some() {
                    "Solte para confirmar · Esc para cancelar".into()
                } else if pointer.5.active == crate::modes::GameMode::Extreme {
                    "Extremo · Linhas só podem crescer pelas pontas · Veículos alocados são permanentes".into()
                } else if pointer.5.active == crate::modes::GameMode::Endless {
                    format!(
                        "Infinito · Próxima melhoria: {:.0} passageiros/dia · Média dos últimos sete dias",
                        pointer.6.next_target()
                    )
                } else {
                    String::new()
                }
            }
        };
        if text.0 != value {
            text.0 = value;
        }
    }
    for mut transform in &mut hands {
        transform.rotation = Quat::from_rotation_z(
            -clock.elapsed / crate::state::DAY_SECONDS * std::f32::consts::TAU,
        );
    }
}
type HoverAreas<'w, 's> = (
    Query<'w, 's, (Entity, &'static UiButton, &'static GlobalTransform)>,
    Query<'w, 's, (&'static UiHover, &'static GlobalTransform)>,
);
fn buttons(
    camera: Single<(&Camera, &GlobalTransform), With<MapCamera>>,
    window: Single<&Window>,
    mouse: Res<ButtonInput<MouseButton>>,
    assets: Res<UiAssets>,
    areas: HoverAreas,
    mut fills: Query<(&ChildOf, &mut MeshMaterial2d<ColorMaterial>), With<ButtonFill>>,
    feedback: (MessageWriter<SessionAction>, ResMut<HoverHint>),
) {
    let (mut actions, mut hint) = feedback;
    let (buttons, tooltips) = areas;
    let (camera, global) = *camera;
    let pointer = window
        .cursor_position()
        .and_then(|p| camera.viewport_to_world_2d(global, p).ok());
    let mut hovered_hint = None;
    for (entity, button, transform) in &buttons {
        let hovered = pointer.is_some_and(|p| button.contains(transform, p));
        if hovered {
            hovered_hint = stock_icons::hint(button.action);
        }
        for (parent, mut material) in &mut fills {
            if parent.parent() == entity {
                material.0 = if hovered {
                    assets.hover.clone()
                } else {
                    assets.background.clone()
                };
            }
        }
        if hovered
            && mouse.just_pressed(MouseButton::Left)
            && !matches!(
                button.action,
                SessionAction::DeployTrain | SessionAction::AttachCarriage
            )
        {
            actions.write(button.action);
        }
    }
    for (tooltip, transform) in &tooltips {
        if pointer.is_some_and(|p| tooltip.contains(transform, p)) {
            hovered_hint = Some(tooltip.text);
        }
    }
    if hint.0 != hovered_hint {
        hint.0 = hovered_hint;
    }
}
fn fade_text(
    time: Res<Time<Real>>,
    state: Res<State<GameState>>,
    mut texts: Query<(Ref<FadeText>, &mut TextColor)>,
) {
    for (fade, mut color) in &mut texts {
        // Rebuilding controls within the same screen must not flash the whole UI.
        if fade.is_added() && !state.is_changed() {
            color.0.set_alpha(1.);
            continue;
        }
        let alpha = color.0.alpha();
        if alpha < 1. {
            color
                .0
                .set_alpha((alpha + time.delta_secs() / 0.25).min(1.));
        }
    }
}

//! Font and vector assets owned by the UI plugin.
use super::*;

#[derive(Resource)]
pub(super) struct UiAssets {
    pub(super) square: Handle<Mesh>,
    pub(super) circle: Handle<Mesh>,
    pub(super) background: Handle<ColorMaterial>,
    pub(super) hover: Handle<ColorMaterial>,
    pub(super) muted: Handle<ColorMaterial>,
    pub(super) ink: Handle<ColorMaterial>,
    pub(super) veil: Handle<ColorMaterial>,
    pub(super) previews: [city_preview::Preview; crate::game::maps::CityMap::COUNT],
}

pub(super) fn setup_assets(
    mut commands: Commands,
    mut line_materials: ResMut<crate::presentation::palette::LineMaterials>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    mut fonts: ResMut<Assets<Font>>,
) {
    // Embed a complete Latin font: the engine default subset omits Portuguese accents.
    fonts
        .insert(
            AssetId::default(),
            Font::from_bytes(
                include_bytes!("../../../assets/fonts/IBMPlexSans-Regular.ttf").to_vec(),
            ),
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
        veil: materials.add(config::BACKGROUND.with_alpha(0.82)),
    });
}

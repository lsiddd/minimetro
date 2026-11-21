//! Font and vector assets owned by the UI plugin.
use super::*;

#[derive(Resource, Debug, serde::Serialize)]
pub struct FontProvenance {
    pub regular_source: String,
    pub bold_source: String,
    pub regular_bytes: usize,
    pub bold_bytes: usize,
}
#[derive(Resource)]
pub(super) struct UiAssets {
    pub(super) bold: Handle<Font>,
    pub(super) menu_background: Handle<ColorMaterial>,
    pub(super) menu_accent: Handle<ColorMaterial>,
    pub(super) selection_accent: Handle<ColorMaterial>,
    pub(super) white: Handle<ColorMaterial>,
    pub(super) vignette: Handle<Mesh>,
    pub(super) menu_lines: [Handle<ColorMaterial>; 6],
    pub(super) square: Handle<Mesh>,
    pub(super) circle: Handle<Mesh>,
    pub(super) semicircle: Handle<Mesh>,
    pub(super) triangle: Handle<Mesh>,
    pub(super) background: Handle<ColorMaterial>,
    pub(super) hover: Handle<ColorMaterial>,
    pub(super) muted: Handle<ColorMaterial>,
    pub(super) ink: Handle<ColorMaterial>,
    pub(super) veil: Handle<ColorMaterial>,
    pub(super) previews: [city_preview::Preview; crate::game::maps::CityMap::COUNT],
}

pub(super) fn setup_assets(
    mut commands: Commands,
    mut theme: ResMut<ThemeMaterials>,
    mut line_materials: ResMut<crate::presentation::palette::LineMaterials>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    mut fonts: ResMut<Assets<Font>>,
) {
    // System fonts are read at runtime; no proprietary font is distributed.
    // Arial is metrically compatible with Helvetica; fall back to the licensed
    // embedded Latin face on hosts without either family.
    let system_font = |paths: &[&str]| {
        paths.iter().find_map(|path| {
            std::fs::read(path)
                .ok()
                .map(|bytes| ((*path).to_owned(), bytes))
        })
    };
    let (regular_source, regular) = system_font(&[
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ])
    .unwrap_or_else(|| {
        (
            "embedded/IBMPlexSans-Regular.ttf".to_owned(),
            include_bytes!("../../../assets/fonts/IBMPlexSans-Regular.ttf").to_vec(),
        )
    });
    let (bold_source, bold_data) = system_font(&[
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ])
    .unwrap_or_else(|| (regular_source.clone(), regular.clone()));
    commands.insert_resource(FontProvenance {
        regular_source,
        bold_source,
        regular_bytes: regular.len(),
        bold_bytes: bold_data.len(),
    });
    fonts
        .insert(AssetId::default(), Font::from_bytes(regular))
        .expect("Default font asset");
    let bold = fonts.add(Font::from_bytes(bold_data));
    let previews =
        city_preview::assets(&mut meshes, &mut materials, &mut line_materials, &mut theme);
    commands.insert_resource(UiAssets {
        previews,
        bold,
        menu_background: theme.add(&mut materials, ThemeRole::MenuBackground, 1.),
        menu_accent: theme.add(&mut materials, ThemeRole::MenuAccent, 1.),
        selection_accent: theme.add(&mut materials, ThemeRole::SelectionAccent, 1.),
        white: theme.add(&mut materials, ThemeRole::White, 0.999),
        vignette: meshes.add(vignette_mesh()),
        menu_lines: [
            (224, 198, 98),
            (106, 187, 205),
            (218, 93, 106),
            (108, 180, 97),
            (99, 143, 194),
            (228, 151, 93),
        ]
        .map(|(r, g, b)| materials.add(Color::srgb_u8(r, g, b))),
        square: meshes.add(Rectangle::new(1.0, 1.0)),
        circle: meshes.add(Circle::new(1.0)),
        semicircle: meshes.add(CircularSector::new(1., std::f32::consts::FRAC_PI_2)),
        triangle: meshes.add(crate::presentation::shapes::filled(
            crate::game::stations::Shape::Triangle,
        )),
        background: theme.add(&mut materials, ThemeRole::StationInterior, 1.),
        hover: theme.add(&mut materials, ThemeRole::Hover, 1.),
        muted: theme.add(&mut materials, ThemeRole::Muted, 1.),
        ink: theme.add(&mut materials, ThemeRole::MenuInk, 1.),
        veil: theme.add(&mut materials, ThemeRole::Veil, 0.82),
    });
}

fn vignette_mesh() -> Mesh {
    use bevy::{
        asset::RenderAssetUsages,
        mesh::{Indices, PrimitiveTopology},
    };
    let mut positions = Vec::new();
    let mut colors = Vec::new();
    let mut indices = Vec::new();
    for y in 0..=24 {
        for x in 0..=32 {
            let p = Vec2::new(x as f32 / 32. - 0.5, y as f32 / 24. - 0.5);
            positions.push([p.x, p.y, 0.]);
            let q = p * 2.;
            colors.push([
                0.,
                0.,
                0.,
                0.34 * q.x * q.x * q.y * q.y + 0.065 * q.length_squared(),
            ]);
            if x < 32 && y < 24 {
                let i = y * 33 + x;
                indices.extend([i, i + 1, i + 33, i + 1, i + 34, i + 33]);
            }
        }
    }
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colors)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0., 0., 1.]; 33 * 25])
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, vec![[0., 0.]; 33 * 25])
    .with_inserted_indices(Indices::U32(indices))
}

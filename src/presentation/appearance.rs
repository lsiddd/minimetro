//! Reversible day/night palette across vector materials, text and the camera clear colour.
use crate::application::settings::Appearance;
use bevy::prelude::*;
const PALETTE: [([f32; 3], [f32; 3]); 13] = [
    ([0.965, 0.957, 0.937], [0.08, 0.10, 0.12]),
    ([0.19, 0.21, 0.23], [0.86, 0.88, 0.90]),
    ([0.49, 0.50, 0.49], [0.60, 0.64, 0.66]),
    ([0.66, 0.81, 0.85], [0.16, 0.29, 0.35]),
    ([0.25, 0.34, 0.37], [0.68, 0.74, 0.77]),
    ([0.91, 0.89, 0.84], [0.18, 0.22, 0.25]),
    ([0.2, 0.22, 0.23], [0.85, 0.87, 0.89]),
    ([0.65, 0.65, 0.63], [0.60, 0.62, 0.63]),
    ([0.48, 0.50, 0.51], [0.60, 0.64, 0.68]),
    ([198. / 255., 231. / 255., 248. / 255.], [0.12, 0.26, 0.34]),
    ([106. / 255., 203. / 255., 236. / 255.], [0.20, 0.43, 0.54]),
    ([210. / 255., 233. / 255., 247. / 255.], [0.13, 0.27, 0.36]),
    ([107. / 255., 192. / 255., 219. / 255.], [0.21, 0.44, 0.56]),
];
pub trait AppearancePalette {
    fn background(self) -> Color;
    fn color(self, color: Color) -> Color;
}
impl AppearancePalette for Appearance {
    fn background(self) -> Color {
        self.color(crate::presentation::config::BACKGROUND)
    }
    /// Only presentation neutrals change; line colours retain their identity.
    fn color(self, color: Color) -> Color {
        let rgba = color.to_srgba();
        let rgb = [rgba.red, rgba.green, rgba.blue];
        for (day, night) in PALETTE {
            let (source, target) = if self.night {
                (day, night)
            } else {
                (night, day)
            };
            if rgb
                .iter()
                .zip(source)
                .all(|(a, b)| (*a - b).abs() < 0.000001)
            {
                return Color::srgba(target[0], target[1], target[2], rgba.alpha);
            }
        }
        color
    }
}
pub struct AppearancePlugin;
impl Plugin for AppearancePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Appearance>()
            .init_resource::<crate::presentation::palette::LineMaterials>()
            .add_systems(
                PostUpdate,
                apply
                    .after(bevy::transform::TransformSystems::Propagate)
                    .before(bevy::asset::AssetEventSystems),
            );
    }
}
fn apply(
    appearance: Res<Appearance>,
    registry: Res<crate::presentation::palette::LineMaterials>,
    maps: Option<Res<crate::game::maps::MapSelection>>,
    mut clear: ResMut<ClearColor>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    mut texts: Query<&mut TextColor>,
) {
    if appearance.is_changed() {
        clear.0 = appearance.background();
    }
    // Inspect immutable assets first. Only changed colours produce GPU asset updates.
    // Newly created islands, menus and previews receive the palette in the same frame.
    let changes = materials
        .iter()
        .filter_map(|(id, material)| {
            let color = appearance.color(material.color);
            (color != material.color).then_some((id, color))
        })
        .collect::<Vec<_>>();
    for (id, color) in changes {
        if let Some(mut material) = materials.get_mut(id) {
            material.color = color;
        }
    }
    crate::presentation::palette::apply(
        appearance.alternative_lines,
        maps.map_or(crate::game::maps::CityMap::Procedural, |maps| maps.active),
        &registry,
        &mut materials,
    );
    for mut text in &mut texts {
        let color = appearance.color(text.0);
        if color != text.0 {
            text.0 = color;
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn palettes_reverse_without_changing_opacity_or_line_identity() {
        let night = Appearance {
            night: true,
            ..default()
        };
        let day = Appearance::default();
        for (source, target) in PALETTE {
            for alpha in [0., 0.3, 0.6, 1.] {
                let original = Color::srgba(source[0], source[1], source[2], alpha);
                assert_eq!(
                    night.color(original),
                    Color::srgba(target[0], target[1], target[2], alpha)
                );
                assert_eq!(day.color(night.color(original)), original);
            }
        }
        for line in crate::presentation::palette::LINE_COLORS {
            assert_eq!(night.color(line), line);
        }
    }
    #[test]
    fn new_materials_and_fading_text_receive_the_palette_without_rebuilding_the_scene() {
        let mut app = App::new();
        app.init_resource::<Appearance>()
            .init_resource::<crate::presentation::palette::LineMaterials>()
            .init_resource::<Assets<ColorMaterial>>()
            .insert_resource(ClearColor(crate::presentation::config::BACKGROUND))
            .add_systems(Update, apply);
        let entity = app
            .world_mut()
            .spawn(TextColor(Color::srgba(0.19, 0.21, 0.23, 0.3)))
            .id();
        app.world_mut().resource_mut::<Appearance>().night = true;
        app.update();
        assert_eq!(
            app.world().get::<TextColor>(entity).unwrap().0,
            Color::srgba(0.86, 0.88, 0.90, 0.3)
        );
        let handle = app
            .world_mut()
            .resource_mut::<Assets<ColorMaterial>>()
            .add(crate::presentation::config::BACKGROUND);
        app.update();
        assert_eq!(
            app.world()
                .resource::<Assets<ColorMaterial>>()
                .get(&handle)
                .unwrap()
                .color,
            Appearance {
                night: true,
                ..default()
            }
            .background()
        );
        app.world_mut().resource_mut::<Appearance>().night = false;
        app.update();
        assert_eq!(
            app.world()
                .resource::<Assets<ColorMaterial>>()
                .get(&handle)
                .unwrap()
                .color,
            crate::presentation::config::BACKGROUND
        );
        assert_eq!(
            app.world().get::<TextColor>(entity).unwrap().0,
            Color::srgba(0.19, 0.21, 0.23, 0.3)
        );
    }
}

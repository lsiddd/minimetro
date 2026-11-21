//! Explicit material/text roles. Theme changes never infer identity from RGB.
use crate::{
    application::settings::Appearance,
    game::{maps::CityMap, state::GameState},
};
use bevy::prelude::*;

#[derive(Component, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ThemeRole {
    MapBackground,
    MenuBackground,
    StationInterior,
    Ink,
    MenuInk,
    Muted,
    Water,
    Shore,
    Portal,
    Hover,
    Veil,
    White,
    MenuAccent,
    SelectionAccent,
    Warning,
}
impl ThemeRole {
    pub fn color(self, night: bool, city: CityMap) -> Color {
        use ThemeRole::*;
        let rgb = match (self, night) {
            (MapBackground, false) => [240, 240, 240],
            (MapBackground, true) => [48, 48, 48],
            (MenuBackground, false) => [233, 233, 233],
            (MenuBackground, true) => [54, 50, 55],
            (StationInterior, false) => [250, 250, 250],
            (StationInterior, true) => [46, 46, 46],
            (Ink | Portal, false) => [68, 51, 51],
            (Ink | Portal, true) => [220, 220, 220],
            (MenuInk, false) => [54, 50, 55],
            (MenuInk, true) => [243, 243, 243],
            (Muted, false) => [142, 142, 142],
            (Muted, true) => [158, 158, 158],
            (Water, true) => [83, 124, 144],
            (Shore, true) => [76, 111, 127],
            (Water, false) if city == CityMap::London => [197, 232, 250],
            (Shore, false) if city == CityMap::London => [100, 204, 245],
            (Water, false) => return crate::presentation::palette::water(city).0,
            (Shore, false) => {
                let (water, bank) = crate::presentation::palette::water(city);
                return bank.unwrap_or(water);
            }
            (Hover, false) => [220, 220, 216],
            (Hover, true) => [70, 66, 71],
            (Veil, false) => [250, 250, 250],
            (Veil, true) => [48, 48, 48],
            (White, _) => [243, 243, 243],
            (MenuAccent, _) => [82, 145, 190],
            (SelectionAccent, _) => [224, 198, 98],
            (Warning, _) => [225, 61, 48],
        };
        Color::srgb(
            rgb[0] as f32 / 255.,
            rgb[1] as f32 / 255.,
            rgb[2] as f32 / 255.,
        )
    }
    pub fn day(self) -> Color {
        self.color(false, CityMap::London)
    }
}
#[derive(Resource, Default)]
pub struct ThemeMaterials {
    entries: Vec<(Handle<ColorMaterial>, ThemeRole, f32, Option<CityMap>)>,
    cache: std::collections::HashMap<(ThemeRole, u32, Option<u8>), Handle<ColorMaterial>>,
}
impl ThemeMaterials {
    pub fn add(
        &mut self,
        assets: &mut Assets<ColorMaterial>,
        role: ThemeRole,
        alpha: f32,
    ) -> Handle<ColorMaterial> {
        self.add_for_city(assets, role, alpha, None)
    }
    pub fn add_for_city(
        &mut self,
        assets: &mut Assets<ColorMaterial>,
        role: ThemeRole,
        alpha: f32,
        city: Option<CityMap>,
    ) -> Handle<ColorMaterial> {
        let alpha = alpha.clamp(0., 1.);
        let key = (role, alpha.to_bits(), city.map(|city| city as u8));
        if let Some(handle) = self.cache.get(&key) {
            return handle.clone();
        }
        let handle = assets.add(
            role.color(false, city.unwrap_or(CityMap::London))
                .with_alpha(alpha),
        );
        self.entries.push((handle.clone(), role, alpha, city));
        self.cache.insert(key, handle.clone());
        handle
    }
}
pub trait AppearancePalette {
    fn background(self) -> Color;
}
impl AppearancePalette for Appearance {
    fn background(self) -> Color {
        ThemeRole::MapBackground.color(self.night, CityMap::London)
    }
}
pub struct AppearancePlugin;
impl Plugin for AppearancePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Appearance>()
            .init_resource::<ThemeMaterials>()
            .init_resource::<crate::presentation::palette::LineMaterials>()
            .add_systems(
                PostUpdate,
                apply
                    .after(bevy::transform::TransformSystems::Propagate)
                    .before(bevy::asset::AssetEventSystems),
            );
    }
}
type ThemeContext<'w> = (
    Res<'w, Appearance>,
    Res<'w, ThemeMaterials>,
    Res<'w, crate::presentation::palette::LineMaterials>,
    Option<Res<'w, crate::game::maps::MapSelection>>,
    Option<Res<'w, State<GameState>>>,
);
fn apply(
    context: ThemeContext,
    mut clear: ResMut<ClearColor>,
    mut materials: ResMut<Assets<ColorMaterial>>,
    mut texts: Query<(&ThemeRole, &mut TextColor)>,
) {
    let (appearance, roles, registry, maps, state) = context;
    let city = maps.map_or(CityMap::London, |maps| maps.active);
    let backdrop = if state.is_some_and(|state| *state.get() == GameState::Menu) {
        ThemeRole::MenuBackground
    } else {
        ThemeRole::MapBackground
    };
    clear.0 = backdrop.color(appearance.night, city);
    for (handle, role, alpha, fixed_city) in &roles.entries {
        let color = role
            .color(appearance.night, fixed_city.unwrap_or(city))
            .with_alpha(*alpha);
        if let Some(material) = materials.get(handle)
            && material.color != color
        {
            materials.get_mut(handle).unwrap().color = color;
        }
    }
    crate::presentation::palette::apply_theme(
        appearance.alternative_lines,
        appearance.night,
        city,
        &registry,
        &mut materials,
    );
    for (role, mut text) in &mut texts {
        let color = role
            .color(appearance.night, city)
            .with_alpha(text.0.alpha());
        if color != text.0 {
            text.0 = color;
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn semantic_roles_restore_exact_tokens_and_water_in_every_city() {
        for city in CityMap::ALL {
            for role in [
                ThemeRole::Water,
                ThemeRole::MapBackground,
                ThemeRole::StationInterior,
                ThemeRole::Ink,
            ] {
                assert_ne!(role.color(false, city), role.color(true, city));
            }
        }
        assert_eq!(
            ThemeRole::MapBackground.day(),
            Color::srgb_u8(240, 240, 240)
        );
        assert_eq!(
            ThemeRole::StationInterior.day(),
            Color::srgb_u8(250, 250, 250)
        );
        assert_eq!(ThemeRole::Water.day(), Color::srgb_u8(197, 232, 250));
        assert_eq!(
            ThemeRole::MenuBackground.day(),
            Color::srgb_u8(233, 233, 233)
        );
    }
    #[test]
    fn changing_theme_does_not_recolor_unregistered_alerts() {
        let mut app = App::new();
        app.init_resource::<Appearance>()
            .init_resource::<ThemeMaterials>()
            .init_resource::<crate::presentation::palette::LineMaterials>()
            .init_resource::<Assets<ColorMaterial>>()
            .insert_resource(ClearColor::default())
            .add_systems(Update, apply);
        let mut assets = app
            .world_mut()
            .remove_resource::<Assets<ColorMaterial>>()
            .unwrap();
        let warning = assets.add(Color::srgb_u8(237, 46, 36));
        let water = app.world_mut().resource_mut::<ThemeMaterials>().add(
            &mut assets,
            ThemeRole::Water,
            0.3,
        );
        app.insert_resource(assets);
        for night in [true, false, true, false] {
            app.world_mut().resource_mut::<Appearance>().night = night;
            app.update();
            let assets = app.world().resource::<Assets<ColorMaterial>>();
            assert_eq!(
                assets.get(&warning).unwrap().color,
                Color::srgb_u8(237, 46, 36)
            );
            assert_eq!(
                assets.get(&water).unwrap().color,
                ThemeRole::Water
                    .color(night, CityMap::London)
                    .with_alpha(0.3)
            );
        }
    }
}

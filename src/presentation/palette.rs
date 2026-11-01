//! Line-material identity prevents palette changes from recolouring red warnings.
use bevy::prelude::*;
#[derive(Resource, Default)]
pub struct LineMaterials(
    Vec<(
        Handle<ColorMaterial>,
        usize,
        f32,
        Option<crate::game::maps::CityMap>,
    )>,
);
// Seven chromatic colours from the Okabe–Ito palette; this is our alternative
// palette, not a claim to reproduce Mini Metro's exact colourblind theme.
pub const ALTERNATIVE: [Color; 7] = [
    Color::srgb(230. / 255., 159. / 255., 0.),
    Color::srgb(86. / 255., 180. / 255., 233. / 255.),
    Color::srgb(0., 158. / 255., 115. / 255.),
    Color::srgb(240. / 255., 228. / 255., 66. / 255.),
    Color::srgb(0., 114. / 255., 178. / 255.),
    Color::srgb(213. / 255., 94. / 255., 0.),
    Color::srgb(204. / 255., 121. / 255., 167. / 255.),
];
/// City colours approximated from identified gameplay and press references.
pub fn standard(city: crate::game::maps::CityMap) -> [Color; 7] {
    use crate::game::maps::CityMap;
    let colors = match city {
        CityMap::NewYork => Some([
            (238, 53, 46),
            (0, 147, 60),
            (185, 51, 173),
            (0, 57, 166),
            (255, 99, 25),
            (252, 204, 10),
            (153, 102, 51),
        ]),
        CityMap::Lisbon => Some([
            (0, 161, 224),
            (255, 204, 0),
            (0, 153, 102),
            (224, 0, 59),
            (153, 102, 153),
            (244, 128, 36),
            (90, 90, 90),
        ]),
        CityMap::Osaka => Some([
            (230, 0, 18),
            (82, 35, 136),
            (0, 123, 194),
            (0, 158, 85),
            (233, 73, 143),
            (127, 72, 34),
            (164, 169, 0),
        ]),
        CityMap::Shanghai => Some([
            (230, 0, 43),
            (132, 184, 0),
            (250, 211, 0),
            (70, 29, 132),
            (148, 75, 151),
            (214, 0, 110),
            (238, 125, 0),
        ]),
        CityMap::Lagos => Some([
            (0, 92, 171),
            (221, 41, 47),
            (0, 150, 95),
            (240, 180, 0),
            (139, 73, 149),
            (225, 112, 38),
            (105, 81, 61),
        ]),
        _ => None,
    };
    if let Some(colors) = colors {
        return colors
            .map(|(r, g, b)| Color::srgb(r as f32 / 255., g as f32 / 255., b as f32 / 255.));
    }
    if city == crate::game::maps::CityMap::Paris {
        // Only these three unlocked colours are visible in the identified Paris
        // screenshot. Keep the remaining project colours until verified.
        let mut colors = crate::presentation::palette::LINE_COLORS;
        for (index, (r, g, b)) in [(243, 202, 48), (39, 112, 173), (157, 155, 65)]
            .into_iter()
            .enumerate()
        {
            colors[index] = Color::srgb(r as f32 / 255., g as f32 / 255., b as f32 / 255.);
        }
        return colors;
    }
    if city != crate::game::maps::CityMap::London {
        return crate::presentation::palette::LINE_COLORS;
    }
    [
        (250, 204, 6),
        (233, 47, 34),
        (24, 67, 147),
        (13, 158, 213),
        (5, 137, 58),
        (241, 133, 157),
        (179, 93, 58),
    ]
    .map(|(r, g, b)| Color::srgb(r as f32 / 255., g as f32 / 255., b as f32 / 255.))
}
pub fn water(city: crate::game::maps::CityMap) -> (Color, Option<Color>) {
    match city {
        crate::game::maps::CityMap::London => (
            Color::srgb(198. / 255., 231. / 255., 248. / 255.),
            Some(Color::srgb(106. / 255., 203. / 255., 236. / 255.)),
        ),
        crate::game::maps::CityMap::Paris => (
            Color::srgb(210. / 255., 233. / 255., 247. / 255.),
            Some(Color::srgb(107. / 255., 192. / 255., 219. / 255.)),
        ),
        crate::game::maps::CityMap::Procedural => (Color::srgb(0.66, 0.81, 0.85), None),
        _ => (Color::srgb(0.80, 0.90, 0.95), None),
    }
}
pub fn materials(
    assets: &mut Assets<ColorMaterial>,
    registry: &mut LineMaterials,
    alpha: f32,
) -> [Handle<ColorMaterial>; 7] {
    std::array::from_fn(|index| {
        let handle = assets.add(crate::presentation::palette::LINE_COLORS[index].with_alpha(alpha));
        registry.0.push((handle.clone(), index, alpha, None));
        handle
    })
}
/// Fixed-city previews keep their palette when another city's game is suspended.
pub fn city_materials(
    assets: &mut Assets<ColorMaterial>,
    registry: &mut LineMaterials,
    city: crate::game::maps::CityMap,
) -> [Handle<ColorMaterial>; 7] {
    std::array::from_fn(|index| {
        let handle = assets.add(standard(city)[index]);
        registry.0.push((handle.clone(), index, 1., Some(city)));
        handle
    })
}
pub(crate) fn apply(
    alternative: bool,
    city: crate::game::maps::CityMap,
    registry: &LineMaterials,
    assets: &mut Assets<ColorMaterial>,
) {
    let colors = if alternative {
        ALTERNATIVE
    } else {
        standard(city)
    };
    for (handle, index, alpha, fixed_city) in &registry.0 {
        let color = if !alternative && let Some(city) = fixed_city {
            standard(*city)[*index]
        } else {
            colors[*index]
        }
        .with_alpha(*alpha);
        if assets
            .get(handle)
            .is_some_and(|material| material.color != color)
        {
            assets.get_mut(handle).unwrap().color = color;
        }
    }
}
pub const LINE_COLORS: [Color; 7] = [
    Color::srgb(0.88, 0.24, 0.22),
    Color::srgb(0.93, 0.69, 0.12),
    Color::srgb(0.13, 0.48, 0.70),
    Color::srgb(0.20, 0.60, 0.43),
    Color::srgb(0.57, 0.36, 0.66),
    Color::srgb(0.91, 0.47, 0.20),
    Color::srgb(0.32, 0.35, 0.39),
];

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn city_previews_retain_their_own_colours_when_the_active_city_changes() {
        use crate::game::maps::CityMap;
        let mut assets = Assets::default();
        let mut registry = LineMaterials::default();
        let london = city_materials(&mut assets, &mut registry, CityMap::London);
        let paris = city_materials(&mut assets, &mut registry, CityMap::Paris);
        let active = materials(&mut assets, &mut registry, 1.);
        for city in CityMap::ALL {
            for alternative in [true, false] {
                apply(alternative, city, &registry, &mut assets);
                for (handles, expected_city) in [
                    (&london, CityMap::London),
                    (&paris, CityMap::Paris),
                    (&active, city),
                ] {
                    let expected = if alternative {
                        ALTERNATIVE
                    } else {
                        standard(expected_city)
                    };
                    for index in 0..7 {
                        assert_eq!(assets.get(&handles[index]).unwrap().color, expected[index]);
                    }
                }
            }
        }
    }
    #[test]
    fn every_line_and_translucent_preview_switches_without_touching_warning_materials() {
        let mut assets = Assets::default();
        let mut registry = LineMaterials::default();
        let solid = materials(&mut assets, &mut registry, 1.);
        let previews = materials(&mut assets, &mut registry, 0.6);
        let warning = assets.add(crate::presentation::palette::LINE_COLORS[0]);
        for alternative in [true, false, true] {
            apply(
                alternative,
                crate::game::maps::CityMap::Procedural,
                &registry,
                &mut assets,
            );
            let colors = if alternative {
                ALTERNATIVE
            } else {
                crate::presentation::palette::LINE_COLORS
            };
            for index in 0..7 {
                assert_eq!(assets.get(&solid[index]).unwrap().color, colors[index]);
                assert_eq!(
                    assets.get(&previews[index]).unwrap().color,
                    colors[index].with_alpha(0.6)
                );
            }
            assert_eq!(
                assets.get(&warning).unwrap().color,
                crate::presentation::palette::LINE_COLORS[0]
            );
        }
    }
}

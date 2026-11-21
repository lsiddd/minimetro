//! Line-material identity prevents palette changes from recolouring red warnings.
use bevy::prelude::*;
#[derive(Resource, Default)]
pub struct LineMaterials(Vec<LineMaterial>);
struct LineMaterial {
    handle: Handle<ColorMaterial>,
    index: usize,
    alpha: f32,
    city: Option<crate::game::maps::CityMap>,
    occupancy: bool,
}
// Verified Colorblind theme in measurements/assets-decoded.json.
pub const ALTERNATIVE: [Color; 7] = [
    Color::srgb(230. / 255., 159. / 255., 0.),
    Color::srgb(88. / 255., 180. / 255., 233. / 255.),
    Color::srgb(25. / 255., 158. / 255., 105. / 255.),
    Color::srgb(221. / 255., 209. / 255., 1. / 255.),
    Color::srgb(59. / 255., 87. / 255., 152. / 255.),
    Color::srgb(163. / 255., 35. / 255., 36. / 255.),
    Color::srgb(177. / 255., 168. / 255., 184. / 255.),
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
        (252, 207, 5),
        (237, 46, 36),
        (28, 64, 148),
        (7, 159, 219),
        (0, 139, 59),
        (243, 134, 160),
        // JSON.ToColor (0xfc2e48) packs the integer's low eight bits;
        // 315 becomes 59, also verified against the direct PNG palette.
        (176, 95, 59),
    ]
    .map(|(r, g, b)| Color::srgb(r as f32 / 255., g as f32 / 255., b as f32 / 255.))
}
pub fn water(city: crate::game::maps::CityMap) -> (Color, Option<Color>) {
    match city {
        crate::game::maps::CityMap::London => (
            Color::srgb(197. / 255., 232. / 255., 250. / 255.),
            Some(Color::srgb(100. / 255., 204. / 255., 245. / 255.)),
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
        registry.0.push(LineMaterial {
            handle: handle.clone(),
            index,
            alpha,
            city: None,
            occupancy: false,
        });
        handle
    })
}
/// Light, line-tinted occupancy glyphs, separately identified from train bodies.
fn occupancy_color(line: Color) -> Color {
    // Theme.GetPeepColor (0x115bd28), called by the train/line material path.
    // Tube has no explicit passenger-colour override. See implementation/
    // train-passenger-color.md for the retained native evidence.
    let mut color = Hsla::from(line);
    let hue = color.hue;
    color.hue = (hue + 10.).rem_euclid(360.);
    color.lightness += if color.lightness >= 0.7 {
        -0.2
    } else if hue > 90. && hue < 150. {
        0.12
    } else {
        0.3
    };
    let rgba = Srgba::from(color);
    let [r, g, b, a] = [rgba.red, rgba.green, rgba.blue, rgba.alpha]
        .map(|channel| (channel.clamp(0., 1.) * 255.).round() as u8);
    Color::srgba(
        r as f32 / 255.,
        g as f32 / 255.,
        b as f32 / 255.,
        a as f32 / 255.,
    )
}
pub fn occupancy_materials(
    assets: &mut Assets<ColorMaterial>,
    registry: &mut LineMaterials,
) -> [Handle<ColorMaterial>; 7] {
    std::array::from_fn(|index| {
        let handle = assets.add(occupancy_color(LINE_COLORS[index]));
        registry.0.push(LineMaterial {
            handle: handle.clone(),
            index,
            alpha: 1.,
            city: None,
            occupancy: true,
        });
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
        registry.0.push(LineMaterial {
            handle: handle.clone(),
            index,
            alpha: 1.,
            city: Some(city),
            occupancy: false,
        });
        handle
    })
}
#[cfg(test)]
pub(crate) fn apply(
    alternative: bool,
    city: crate::game::maps::CityMap,
    registry: &LineMaterials,
    assets: &mut Assets<ColorMaterial>,
) {
    apply_theme(alternative, false, city, registry, assets);
}
pub(crate) fn apply_theme(
    alternative: bool,
    night: bool,
    city: crate::game::maps::CityMap,
    registry: &LineMaterials,
    assets: &mut Assets<ColorMaterial>,
) {
    let colors_for = |city| {
        if alternative {
            ALTERNATIVE
        } else if night && city == crate::game::maps::CityMap::London {
            [
                (254, 201, 9),
                (233, 81, 41),
                (43, 97, 169),
                (60, 163, 213),
                (56, 137, 49),
                (245, 147, 175),
                (142, 85, 43),
            ]
            .map(|(r, g, b)| Color::srgb_u8(r, g, b))
        } else {
            standard(city)
        }
    };
    let colors = colors_for(city);
    for LineMaterial {
        handle,
        index,
        alpha,
        city: fixed_city,
        occupancy,
    } in &registry.0
    {
        let color = if !alternative && let Some(city) = fixed_city {
            colors_for(*city)[*index]
        } else {
            colors[*index]
        };
        let color = if *occupancy {
            occupancy_color(color)
        } else {
            color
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
    fn london_occupancy_uses_the_recovered_hsl_material_rule() {
        use crate::game::maps::CityMap;
        let colors = standard(CityMap::London);
        assert_eq!(occupancy_color(colors[0]), Color::srgb_u8(254, 252, 156));
        assert_eq!(occupancy_color(colors[1]), Color::srgb_u8(249, 193, 177));
        assert_eq!(occupancy_color(colors[2]), Color::srgb_u8(103, 119, 226));
        let darkened = occupancy_color(Color::from(Hsla::new(0., 1., 0.8, 1.)));
        assert_eq!(darkened, Color::srgb_u8(255, 85, 51));
    }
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

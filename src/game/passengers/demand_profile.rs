//! Origin-dependent destination eligibility. Rates remain independently calibrated.

use crate::game::stations::Shape;
/// Triangle demand follows the developer's documented circle/star/pentagon rule.
/// Other origins retain their existing profile pending verified per-shape rates.
pub(super) fn allows(origin: Shape, destination: Shape) -> bool {
    origin != destination
        && (origin != Shape::Triangle
            || matches!(destination, Shape::Circle | Shape::Star | Shape::Pentagon))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn triangles_only_generate_the_three_documented_destination_types() {
        let allowed = Shape::ALL
            .into_iter()
            .filter(|shape| allows(Shape::Triangle, *shape))
            .collect::<Vec<_>>();
        assert_eq!(allowed, vec![Shape::Circle, Shape::Pentagon, Shape::Star]);
        for shape in Shape::ALL {
            assert!(!allows(shape, shape));
        }
    }
}

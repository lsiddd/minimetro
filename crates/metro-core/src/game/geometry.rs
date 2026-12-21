//! Shared map geometry, used by rendering and train movement.
use bevy::prelude::*;

/// A schematic route made of horizontal, vertical and 45-degree segments.
pub fn route_points(a: Vec2, b: Vec2) -> [Vec2; 3] {
    let delta = b - a;
    let diagonal = delta.abs().min_element();
    [a, a + delta.signum() * diagonal, b]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn routes_end_at_stations_and_use_octilinear_segments() {
        for b in [Vec2::new(100.0, 40.0), Vec2::new(-20.0, 60.0), Vec2::ZERO] {
            let points = route_points(Vec2::ZERO, b);
            assert_eq!(points[0], Vec2::ZERO);
            assert_eq!(points[2], b);
            for pair in points.windows(2) {
                let d = (pair[1] - pair[0]).abs();
                assert!(d.x == 0.0 || d.y == 0.0 || (d.x - d.y).abs() < 0.001);
            }
        }
    }
}

/// Arc-length parametrized polyline with a rounded schematic corner.
/// Reversing the endpoints reverses precisely the same track.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "Vec<[f32; 2]>", into = "Vec<[f32; 2]>")]
pub struct TrackPath {
    points: Vec<Vec2>,
    cumulative: Vec<f32>,
    length: f32,
}

impl TrackPath {
    pub fn points(&self) -> &[Vec2] {
        &self.points
    }
    pub fn length(&self) -> f32 {
        self.length
    }
    pub fn into_points(self) -> Vec<Vec2> {
        self.points
    }

    pub fn between(a: Vec2, b: Vec2) -> Self {
        Self::from_points(Self::direct_points(a, b))
    }

    pub(crate) fn direct_points(a: Vec2, b: Vec2) -> Vec<Vec2> {
        Self::rounded_points(a, b, 16.)
    }

    pub fn rounded(a: Vec2, b: Vec2, radius: f32) -> Self {
        Self::from_points(Self::rounded_points(a, b, radius))
    }

    fn rounded_points(a: Vec2, b: Vec2, radius: f32) -> Vec<Vec2> {
        let reverse = a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)).is_gt();
        let [start, corner, end] = if reverse {
            route_points(b, a)
        } else {
            route_points(a, b)
        };
        let incoming = corner - start;
        let outgoing = end - corner;
        let trim = radius
            .max(0.)
            .min(incoming.length() * 0.45)
            .min(outgoing.length() * 0.45);
        let mut points = Vec::with_capacity(if trim > 0.001 { 19 } else { 2 });
        points.push(start);
        if trim > 0.001 {
            let before = corner - incoming.normalize() * trim;
            let after = corner + outgoing.normalize() * trim;
            points.push(before);
            for i in 1..=16 {
                let t = i as f32 / 16.0;
                points.push(
                    (1.0 - t).powi(2) * before + 2.0 * (1.0 - t) * t * corner + t * t * after,
                );
            }
        }
        points.push(end);
        if reverse {
            points.reverse();
        }
        points
    }

    pub fn from_points(mut points: Vec<Vec2>) -> Self {
        if points.is_empty() {
            points.push(Vec2::ZERO);
        }
        points.dedup_by(|a, b| a.distance_squared(*b) < 0.000001);
        let mut cumulative = Vec::with_capacity(points.len());
        cumulative.push(0.0);
        for pair in points.windows(2) {
            cumulative.push(cumulative.last().unwrap() + pair[0].distance(pair[1]));
        }
        let length = *cumulative.last().unwrap();
        Self {
            points,
            cumulative,
            length,
        }
    }

    pub fn reversed(&self) -> Self {
        Self::from_points(self.points.iter().rev().copied().collect())
    }

    pub(crate) fn sample_distances(&self, spacing: f32) -> Vec<f32> {
        let steps = (self.length / spacing).ceil().max(1.) as usize;
        let mut distances = Vec::with_capacity(self.cumulative.len() + steps + 1);
        distances.extend_from_slice(&self.cumulative);
        distances.extend((0..=steps).map(|index| self.length * index as f32 / steps as f32));
        distances.sort_by(f32::total_cmp);
        distances.dedup_by(|a, b| (*a - *b).abs() < 0.001);
        *distances.last_mut().unwrap() = self.length;
        distances
    }
    pub(crate) fn tangent(&self, distance: f32) -> Vec2 {
        (self.position_at((distance + 6.).min(self.length))
            - self.position_at((distance - 6.).max(0.)))
        .normalize_or_zero()
    }

    /// Parallel lane with a smooth approach back to each station centre.
    pub fn parallel(&self, offset: f32) -> Self {
        if offset.abs() < 0.001 || self.length < 0.001 {
            return self.clone();
        }
        let distances = self.sample_distances(8.);
        let fan = 48.0_f32.min(self.length * 0.4);
        Self::from_points(
            distances
                .into_iter()
                .map(|distance| {
                    let position = self.position_at(distance);
                    let tangent = self.tangent(distance);
                    let t = (distance.min(self.length - distance) / fan).clamp(0., 1.);
                    let taper = t * t * (3. - 2. * t);
                    position + tangent.perp() * offset * taper
                })
                .collect(),
        )
    }

    /// Closest arc-distance and perpendicular error for direct track placement.
    pub fn project(&self, point: Vec2) -> (f32, f32) {
        let mut best = (0.0, point.distance(self.points[0]));
        for (i, pair) in self.points.windows(2).enumerate() {
            let delta = pair[1] - pair[0];
            let t = ((point - pair[0]).dot(delta) / delta.length_squared()).clamp(0.0, 1.0);
            let error = point.distance(pair[0] + delta * t);
            if error < best.1 {
                best = (self.cumulative[i] + delta.length() * t, error);
            }
        }
        best
    }

    /// Project four samples onto the same track, retaining the scalar tie order.
    pub(crate) fn project_four(&self, points: [Vec2; 4]) -> [(f32, f32); 4] {
        let x = Vec4::from_array(points.map(|p| p.x));
        let y = Vec4::from_array(points.map(|p| p.y));
        let mut arc = Vec4::ZERO;
        let mut error = Vec4::from_array(points.map(|p| p.distance(self.points[0])));
        for (i, pair) in self.points.windows(2).enumerate() {
            let dx = Vec4::splat(pair[1].x - pair[0].x);
            let dy = Vec4::splat(pair[1].y - pair[0].y);
            let start_x = Vec4::splat(pair[0].x);
            let start_y = Vec4::splat(pair[0].y);
            let squared = dx * dx + dy * dy;
            let t =
                (((x - start_x) * dx + (y - start_y) * dy) / squared).clamp(Vec4::ZERO, Vec4::ONE);
            let ex = x - (start_x + dx * t);
            let ey = y - (start_y + dy * t);
            let distance = (ex * ex + ey * ey).sqrt();
            let closer = distance.cmplt(error);
            let along = Vec4::splat(self.cumulative[i]) + squared.sqrt() * t;
            arc = Vec4::select(closer, along, arc);
            error = Vec4::select(closer, distance, error);
        }
        std::array::from_fn(|i| (arc[i], error[i]))
    }

    /// Returns a position and tangent angle, clamped to the track's endpoints.
    pub fn sample(&self, distance: f32) -> (Vec2, f32) {
        let (point, delta) = self.interpolate(distance);
        (point, delta.to_angle())
    }

    pub(crate) fn position_at(&self, distance: f32) -> Vec2 {
        self.interpolate(distance).0
    }

    fn interpolate(&self, distance: f32) -> (Vec2, Vec2) {
        if self.points.len() < 2 {
            return (self.points[0], Vec2::X);
        }
        let d = distance.clamp(0.0, self.length);
        let end = self
            .cumulative
            .partition_point(|v| *v < d)
            .clamp(1, self.points.len() - 1);
        let start = end - 1;
        let delta = self.points[end] - self.points[start];
        if d == self.length {
            return (*self.points.last().unwrap(), delta);
        }
        let fraction = (d - self.cumulative[start]) / delta.length();
        (self.points[start] + delta * fraction, delta)
    }
}

#[cfg(test)]
mod track_tests {
    use super::*;
    #[test]
    fn batched_projections_match_scalar_errors_and_arc_distances() {
        let start = Vec2::new(-83.25, 19.5);
        let corner = Vec2::new(32., -87.5);
        for end in [start, Vec2::new(-83.25, 125.), Vec2::new(208.5, -107.75)] {
            let direct = TrackPath::between(start, end);
            for path in [
                direct.reversed(),
                direct.parallel(4.),
                TrackPath::from_points(vec![start, corner, end, corner]),
                direct,
            ] {
                for d in path.sample_distances(1.5) {
                    let p = path.position_at(d);
                    let queries = [start, p, p + Vec2::splat(1.5), p + Vec2::new(-1.25, 0.25)];
                    assert_eq!(path.project_four(queries), queries.map(|q| path.project(q)));
                }
            }
        }
    }

    #[test]
    fn reverse_travel_uses_exactly_the_same_track() {
        let a = Vec2::new(-100.0, 20.0);
        let b = Vec2::new(160.0, 180.0);
        let forward = TrackPath::between(a, b);
        let reverse = TrackPath::between(b, a);
        assert!((forward.length - reverse.length).abs() < 0.001);
        for i in 0..=100 {
            let d = forward.length * i as f32 / 100.0;
            assert!(
                forward
                    .sample(d)
                    .0
                    .distance(reverse.sample(reverse.length - d).0)
                    < 0.001
            );
        }
    }
    #[test]
    fn sampling_is_by_travelled_distance_and_handles_degenerate_tracks() {
        let path = TrackPath::between(Vec2::ZERO, Vec2::new(300.0, 120.0));
        let mut previous = path.sample(0.0).0;
        for i in 1..=1000 {
            let next = path.sample(path.length * i as f32 / 1000.0).0;
            assert!((next.distance(previous) - path.length / 1000.0).abs() < 0.002);
            previous = next;
        }
        let zero = TrackPath::between(Vec2::ONE, Vec2::ONE);
        assert_eq!(zero.sample(50.0).0, Vec2::ONE);
        assert_eq!(path.sample(-20.0).0, Vec2::ZERO);
        assert_eq!(path.sample(f32::MAX).0, Vec2::new(300.0, 120.0));
    }
}

#[cfg(test)]
mod projection_tests {
    use super::*;
    #[test]
    fn direct_placement_projects_onto_the_rounded_track_in_both_directions() {
        let a = Vec2::new(-200.0, -100.0);
        let b = Vec2::new(100.0, 30.0);
        for path in [TrackPath::between(a, b), TrackPath::between(b, a)] {
            for i in 0..100 {
                let distance = path.length * i as f32 / 100.0;
                let point = path.sample(distance).0;
                let (projected, error) = path.project(point);
                assert!(error < 0.001);
                assert!((projected - distance).abs() < 0.001);
            }
        }
        assert_eq!(
            TrackPath::between(a, a).project(a + Vec2::Y * 5.0),
            (0.0, 5.0)
        );
    }
}

impl From<TrackPath> for Vec<[f32; 2]> {
    fn from(value: TrackPath) -> Self {
        value
            .points
            .into_iter()
            .map(|point| point.to_array())
            .collect()
    }
}
impl TryFrom<Vec<[f32; 2]>> for TrackPath {
    type Error = &'static str;
    fn try_from(points: Vec<[f32; 2]>) -> Result<Self, Self::Error> {
        if points.is_empty()
            || points.len() > 100_000
            || points
                .iter()
                .any(|v| v.iter().any(|v| !v.is_finite() || v.abs() > 1_000_000.))
        {
            return Err("invalid track geometry");
        }
        Ok(Self::from_points(
            points.into_iter().map(Vec2::from_array).collect(),
        ))
    }
}

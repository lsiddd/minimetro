//! Per-line locomotive slots, including trains still travelling to a transfer point.
use crate::game::{modes::GameMode, network::LINE_COLORS, transfers::PendingTransfer};
use bevy::prelude::*;
pub const MAX_TRAINS_PER_LINE: usize = 4;
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LineLoad(pub [usize; LINE_COLORS.len()]);
impl LineLoad {
    pub fn collect(
        vehicles: impl IntoIterator<Item = (Entity, usize, Option<PendingTransfer>)>,
        ignore_reservation: Option<Entity>,
    ) -> Self {
        let mut load = Self::default();
        for (entity, line, pending) in vehicles {
            load.reserve(line);
            if Some(entity) != ignore_reservation
                && let Some(PendingTransfer::Locomotive(Some(target))) = pending
                && line != target.line
            {
                load.reserve(target.line);
            }
        }
        load
    }
    pub fn reserve(&mut self, line: usize) {
        if let Some(count) = self.0.get_mut(line) {
            *count += 1;
        }
    }
    pub fn allows(self, line: usize, source_line: Option<usize>, mode: GameMode) -> bool {
        self.allows_for_city(
            line,
            source_line,
            mode,
            crate::game::maps::CityMap::Procedural,
        )
    }
    pub fn allows_for_city(
        self,
        line: usize,
        source_line: Option<usize>,
        mode: GameMode,
        city: crate::game::maps::CityMap,
    ) -> bool {
        self.0.get(line).is_some_and(|count| {
            source_line == Some(line)
                || mode == GameMode::Creative
                || *count < city.rules().trains_per_line()
        })
    }
}
/// Ignore this vehicle's own incoming reservation when revalidating its arrival.
pub(crate) fn available(world: &mut World, line: usize, source: Option<Entity>) -> bool {
    let mode = world.resource::<crate::game::modes::ModeSelection>().active;
    let city = world
        .get_resource::<crate::game::maps::MapSelection>()
        .map_or(crate::game::maps::CityMap::Procedural, |maps| maps.active);
    let source_line = source.and_then(|source| {
        world
            .get::<crate::game::simulation::Train>(source)
            .map(|train| train.line)
    });
    let load = LineLoad::collect(
        world
            .query::<(
                Entity,
                &crate::game::simulation::Train,
                Option<&PendingTransfer>,
            )>()
            .iter(world)
            .map(|(entity, train, pending)| (entity, train.line, pending.copied())),
        source,
    );
    load.allows_for_city(line, source_line, mode, city)
}

//! Per-line locomotive slots, including trains still travelling to a transfer point.
use crate::game::{
    modes::GameMode,
    network::{MAX_LINES, Network},
    simulation::Train,
    transfers::PendingTransfer,
};
use bevy::prelude::*;
pub const MAX_TRAINS_PER_LINE: usize = 4;
pub const MAX_CREATIVE_TRAINS_PER_LINE: usize = 8;
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LineLoad(pub [usize; MAX_LINES]);
impl LineLoad {
    pub fn collect<'a>(
        network: &Network,
        vehicles: impl IntoIterator<Item = (Entity, &'a Train, Option<PendingTransfer>)>,
        ignore_reservation: Option<Entity>,
    ) -> Self {
        let mut load = Self::default();
        for (entity, train, pending) in vehicles {
            load.count_train(
                network,
                train,
                pending.filter(|_| Some(entity) != ignore_reservation),
            );
        }
        load
    }

    /// Count both occupied and reserved slots, returning the line in service.
    pub(crate) fn count_train(
        &mut self,
        network: &Network,
        train: &Train,
        pending: Option<PendingTransfer>,
    ) -> Option<usize> {
        let current = train.route(network).map(|_| train.line);
        self.count_vehicle(current, pending.and_then(|p| p.reserved_line(network)));
        current
    }

    pub(crate) fn count_vehicle(&mut self, current: Option<usize>, incoming: Option<usize>) {
        if let Some(line) = current {
            self.reserve(line);
        }
        if let Some(line) = incoming.filter(|line| Some(*line) != current) {
            self.reserve(line);
        }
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
                || *count
                    < if mode == GameMode::Creative {
                        city.rules()
                            .trains_per_line()
                            .max(MAX_CREATIVE_TRAINS_PER_LINE)
                    } else {
                        city.rules().trains_per_line()
                    }
        })
    }
}
/// Ignore this vehicle's own incoming reservation when revalidating its arrival.
pub(crate) fn available(world: &mut World, line: usize, source: Option<Entity>) -> bool {
    let mode = world.resource::<crate::game::modes::ModeSelection>().active;
    let city = world
        .get_resource::<crate::game::maps::MapSelection>()
        .map_or(crate::game::maps::CityMap::Procedural, |maps| maps.active);
    let mut vehicles = world.query::<(Entity, &Train, Option<&PendingTransfer>)>();
    let network = world.resource::<Network>();
    let source_line = source.and_then(|source| {
        world
            .get::<crate::game::simulation::Train>(source)
            .filter(|t| t.route(network).is_some())
            .map(|train| train.line)
    });
    let load = LineLoad::collect(
        network,
        vehicles
            .iter(world)
            .map(|(entity, train, pending)| (entity, train, pending.copied())),
        source,
    );
    load.allows_for_city(line, source_line, mode, city)
}

#[cfg(test)]
mod fidelity_tests {
    use super::*;
    #[test]
    fn london_limits_four_in_normal_and_eight_in_desktop_creative() {
        let mut load = LineLoad::default();
        load.0[0] = 4;
        assert!(!load.allows_for_city(
            0,
            None,
            GameMode::Normal,
            crate::game::maps::CityMap::London
        ));
        assert!(load.allows_for_city(
            0,
            None,
            GameMode::Creative,
            crate::game::maps::CityMap::London
        ));
        load.0[0] = 7;
        assert!(load.allows_for_city(
            0,
            None,
            GameMode::Creative,
            crate::game::maps::CityMap::London
        ));
        load.0[0] = 8;
        assert!(!load.allows_for_city(
            0,
            None,
            GameMode::Creative,
            crate::game::maps::CityMap::London
        ));
        assert!(load.allows_for_city(
            0,
            Some(0),
            GameMode::Creative,
            crate::game::maps::CityMap::London
        ));
    }
}

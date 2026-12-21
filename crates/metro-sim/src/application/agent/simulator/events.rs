//! Per-advance event detection. Reading passenger messages never drains the audit stream.
use crate::game::{
    commands::{ActionPlan, GameCommand},
    passengers::{Onboard, PassengerEventKind, PassengerServiceEvent, PassengerStop},
    simulation::Train,
    state::Overcrowding,
};
use bevy::{ecs::message::MessageCursor, prelude::*};

pub(super) const CRITICAL: f32 = 0.75;

/// Shared clock grammar for live commands and independent transcript verification.
#[derive(Default, Clone, Copy)]
pub struct PauseBudget(u8);

impl PauseBudget {
    pub fn next(self, plan: &ActionPlan, ticks: u64, weekly: bool) -> Option<Self> {
        match plan.actions.as_slice() {
            [GameCommand::Wait] if !weekly && matches!(ticks, 25 | 75 | 200) => Some(Self(0)),
            [GameCommand::ChooseUpgrade { .. }] if weekly && ticks == 0 => Some(self),
            [GameCommand::Wait | GameCommand::ChooseUpgrade { .. }] => None,
            [_] if !weekly && ticks == 0 && self.0 < 4 => Some(Self(self.0 + 1)),
            _ => None,
        }
    }

    pub fn refused() -> Self {
        Self(4)
    }
}

pub struct Window {
    service: MessageCursor<PassengerServiceEvent>,
    stations: QueryState<(Entity, &'static Overcrowding)>,
    critical: Vec<Entity>,
    count: usize,
    trains: QueryState<Entity, With<Train>>,
    fleet: usize,
}

impl Window {
    pub fn new(world: &mut World) -> Self {
        let mut window = Self {
            service: MessageCursor::default(),
            stations: world.query(),
            critical: Vec::new(),
            count: 0,
            trains: world.query_filtered(),
            fleet: 0,
        };
        window.restart(world);
        window
    }

    pub(super) fn restart(&mut self, world: &World) {
        self.service = world
            .resource::<Messages<PassengerServiceEvent>>()
            .get_cursor_current();
        self.fleet = self.trains.iter(world).count();
        self.critical.clear();
        self.count = 0;
        for (entity, pressure) in self.stations.iter(world) {
            self.count += 1;
            if pressure.fraction() >= CRITICAL {
                self.critical.push(entity);
            }
        }
    }

    pub fn interrupted(&mut self, world: &World) -> bool {
        // A station remaining above the threshold must not cause a one-tick polling loop.
        self.critical.retain(|&entity| {
            world
                .get::<Overcrowding>(entity)
                .is_some_and(|pressure| pressure.fraction() >= CRITICAL)
        });
        let mut count = 0;
        for (entity, pressure) in self.stations.iter(world) {
            count += 1;
            if pressure.fraction() >= CRITICAL && !self.critical.contains(&entity) {
                return true;
            }
        }
        if count > self.count || self.trains.iter(world).count() < self.fleet {
            return true;
        }
        self.service
            .read(world.resource::<Messages<PassengerServiceEvent>>())
            .any(|event| match event.kind {
                PassengerEventKind::Boarded => world
                    .get::<PassengerStop>(event.train)
                    .is_none_or(|stop| !stop.relieving_queue()),
                PassengerEventKind::Transferred | PassengerEventKind::Delivered => world
                    .get::<Onboard>(event.train)
                    .is_none_or(|load| load.passengers.is_empty()),
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::application::agent::Simulator;

    #[test]
    fn pressure_wakes_on_crossing_and_rearms_after_relief() {
        let mut sim = Simulator::new(42);
        let world = sim.app.world_mut();
        let mut events = Window::new(world);
        let station = events.stations.iter(world).next().unwrap().0;
        for (seconds, expected) in [(34., true), (35., false), (20., false), (34., true)] {
            world.get_mut::<Overcrowding>(station).unwrap().seconds = seconds;
            assert_eq!(events.interrupted(world), expected);
            if expected {
                events.restart(world);
            }
        }
    }

    #[test]
    fn transit_stops_on_new_pressure_while_previous_alarms_persist_or_clear() {
        use crate::game::{
            passengers::{Passenger, StationQueue},
            stations::Shape,
        };
        let mut fast = Simulator::new(42);
        let mut reference = Simulator::new(42);
        for sim in [&mut fast, &mut reference] {
            let world = sim.app.world_mut();
            let mut platforms = world.query::<(&mut StationQueue, &mut Overcrowding)>();
            for ((mut queue, mut pressure), (seconds, crowded)) in
                platforms
                    .iter_mut(world)
                    .zip([(33., true), (38., true), (34., false)])
            {
                if crowded {
                    queue.passengers.extend([Passenger::new(Shape::Square); 12]);
                }
                pressure.seconds = seconds;
            }
        }
        let mut events = Window::new(reference.app.world_mut());
        let actual = fast.advance_until_event(200);
        for step in 1..=200 {
            let expected = reference.advance_ticks(1);
            if events.interrupted(reference.app.world()) {
                assert_eq!(actual.executed_ticks, step);
                assert_eq!(actual.observation, expected.observation);
                assert_eq!(fast.decision_window.as_ref().unwrap().critical.len(), 1);
                // Neither of the two ongoing alerts should interrupt the next wait.
                let resumed = fast.advance_until_event(60);
                assert_eq!(resumed.executed_ticks, 60);
                for _ in 0..60 {
                    reference.advance_ticks(1);
                }
                assert_eq!(resumed.observation, reference.observe());
                return;
            }
        }
        panic!("expected pressure crossing");
    }

    #[test]
    fn station_spawn_interrupts_at_its_exact_tick() {
        let mut sim = Simulator::new(42);
        let n = sim.observe().stations.len();
        let advance = sim.advance_until_event(8000);
        assert_eq!(advance.observation.stations.len(), n + 1);
        assert!((1..8000).contains(&advance.executed_ticks));
        let mut reference = Simulator::new(42);
        assert_eq!(
            reference
                .advance_ticks(advance.executed_ticks - 1)
                .observation
                .stations
                .len(),
            n
        );
        assert_eq!(reference.advance_ticks(1).observation, advance.observation);
    }
}

//! Live entity IDs break ties for coincident trains and station replacements.
//! Replaying game-object allocation also reproduces Bevy's future reuse order.
use super::HeadlessState;
use crate::game::{simulation::Train, stations::Station};
use bevy::prelude::*;

#[derive(Clone, Copy)]
enum Change {
    Spawn(Entity),
    Despawn(Entity),
}

#[derive(Clone, Default)]
pub(super) struct EntityHistory {
    changes: Vec<Change>,
}

impl EntityHistory {
    pub(super) fn track(world: &mut World) {
        fn track_component<C: Component>(world: &mut World) {
            world
                .register_component_hooks::<C>()
                .on_add(|mut world, event| {
                    let mut state = world.resource_mut::<HeadlessState>();
                    state.entities.changes.push(Change::Spawn(event.entity));
                })
                .on_despawn(|mut world, event| {
                    let mut state = world.resource_mut::<HeadlessState>();
                    state.entities.changes.push(Change::Despawn(event.entity));
                });
        }
        track_component::<Station>(world);
        track_component::<Train>(world);
    }

    pub(super) fn replay(&self, world: &mut World) {
        for change in &self.changes {
            match *change {
                Change::Spawn(expected) => {
                    let actual = world.spawn_empty().id();
                    assert_eq!(
                        actual, expected,
                        "game entity allocation diverged during exact restore"
                    );
                }
                Change::Despawn(id) => assert!(
                    world.despawn(id),
                    "missing game entity during exact restore"
                ),
            }
        }
    }
}

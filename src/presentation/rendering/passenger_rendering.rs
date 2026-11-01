//! Destination glyphs retain their entities when neighbouring passenger slots change.
use super::{TrainUnit, VectorAssets};
use crate::application::passenger_view::{QUEUE_GLYPH_LIMIT, queue_glyph_position, queue_overflow};
use crate::game::{
    passengers::{Onboard, StationQueue},
    stations::Shape,
};
use bevy::prelude::*;
#[derive(Component)]
pub(super) struct PassengerVisual {
    slot: usize,
    destination: Shape,
}
#[derive(Component)]
pub(super) struct Reveal {
    elapsed: f32,
    size: f32,
}
#[derive(Component)]
pub(super) struct PassengerCount {
    slot: usize,
    count: usize,
}
type Glyphs<'w, 's> = Query<
    'w,
    's,
    (Entity, &'static PassengerVisual, &'static mut Transform),
    Without<PassengerCount>,
>;
type Counts<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static mut PassengerCount,
        &'static mut Text2d,
        &'static mut Transform,
    ),
    Without<PassengerVisual>,
>;
#[derive(Clone, Copy)]
struct Slot {
    index: usize,
    destination: Shape,
    position: Vec3,
    count: Option<usize>,
}
struct Style<'a> {
    assets: &'a VectorAssets,
    material: &'a Handle<ColorMaterial>,
    size: f32,
}
fn sync(
    commands: &mut Commands,
    glyphs: &mut Glyphs,
    labels: &mut Counts,
    children: &Query<&Children>,
    host: Entity,
    slots: &[Slot],
    style: Style,
) {
    // Slots are contiguous. Index the host's own children once instead of
    // scanning every glyph in the city and searching the queue for each one.
    let mut retained = vec![None; slots.len()];
    let mut retained_labels = vec![None; slots.len()];
    if let Ok(children) = children.get(host) {
        for child in children.iter() {
            let Ok((entity, glyph, _)) = glyphs.get(child) else {
                if let Ok((entity, label, _, _)) = labels.get(child) {
                    if slots
                        .get(label.slot)
                        .is_some_and(|slot| slot.count.is_some())
                    {
                        retained_labels[label.slot] = Some(entity);
                    } else {
                        commands.entity(entity).despawn();
                    }
                }
                continue;
            };
            if slots
                .get(glyph.slot)
                .is_some_and(|slot| slot.destination == glyph.destination)
            {
                retained[glyph.slot] = Some(entity);
            } else {
                commands.entity(entity).despawn();
            }
        }
    }
    for slot in slots {
        if let Some(count) = slot.count {
            let position = slot.position + Vec3::new(12., 0., 0.01);
            if let Some(entity) = retained_labels[slot.index] {
                let (_, mut label, mut text, mut transform) = labels.get_mut(entity).unwrap();
                if label.count != count {
                    label.count = count;
                    text.0 = count.to_string();
                }
                if transform.translation != position {
                    transform.translation = position;
                }
            } else {
                commands.entity(host).with_children(|parent| {
                    parent.spawn((
                        PassengerCount {
                            slot: slot.index,
                            count,
                        },
                        Text2d::new(count.to_string()),
                        TextFont::from_font_size(12.)
                            .with_font(style.assets.queue_count_font.clone()),
                        TextColor(Color::srgb(0.19, 0.21, 0.23)),
                        bevy::sprite::Anchor::CENTER_LEFT,
                        Transform::from_translation(position),
                    ));
                });
            }
        }
        if let Some(entity) = retained[slot.index] {
            let (_, _, mut transform) = glyphs.get_mut(entity).unwrap();
            if transform.translation != slot.position {
                transform.translation = slot.position;
            }
        } else {
            commands.entity(host).with_children(|parent| {
                parent.spawn((
                    PassengerVisual {
                        slot: slot.index,
                        destination: slot.destination,
                    },
                    Reveal {
                        elapsed: 0.,
                        size: style.size,
                    },
                    Mesh2d(style.assets.shapes[&slot.destination].clone()),
                    MeshMaterial2d(style.material.clone()),
                    Transform::from_translation(slot.position)
                        .with_scale(Vec3::new(0.001, 0.001, 1.)),
                ));
            });
        }
    }
}
pub(super) fn draw_passengers(
    mut commands: Commands,
    assets: Res<VectorAssets>,
    queues: Query<(
        Entity,
        Ref<StationQueue>,
        Option<Ref<crate::game::interchanges::Interchange>>,
    )>,
    trains: Query<(Entity, Ref<Onboard>)>,
    visuals: (Glyphs, Counts),
    units: Query<(Entity, &TrainUnit)>,
    children: Query<&Children>,
) {
    let (mut previous, mut labels) = visuals;
    for (host, queue, facility) in &queues {
        if !queue.is_changed()
            && !facility
                .as_ref()
                .is_some_and(|facility| facility.is_added())
        {
            continue;
        }
        let slots = queue
            .passengers
            .iter()
            .take(QUEUE_GLYPH_LIMIT)
            .enumerate()
            .map(|(index, passenger)| Slot {
                index,
                destination: passenger.destination,
                position: queue_glyph_position(index, facility.is_some()).extend(0.3),
                count: None,
            })
            .collect::<Vec<_>>();
        let mut slots = slots;
        for count in queue_overflow(&queue, facility.is_some()) {
            slots.push(Slot {
                index: slots.len(),
                destination: count.destination,
                position: count.position.extend(0.3),
                count: Some(count.count),
            });
        }
        sync(
            &mut commands,
            &mut previous,
            &mut labels,
            &children,
            host,
            &slots,
            Style {
                assets: &assets,
                material: &assets.stroke,
                size: 6.4,
            },
        );
    }
    for (host, onboard) in &trains {
        if !onboard.is_changed() {
            continue;
        }
        for (unit_entity, unit) in units.iter().filter(|(_, unit)| unit.train == host) {
            let slots = onboard
                .passengers
                .iter()
                .skip(unit.index * 6)
                .take(6)
                .enumerate()
                .map(|(index, passenger)| Slot {
                    index,
                    destination: passenger.destination,
                    count: None,
                    position: Vec3::new(
                        -7. + (index % 3) as f32 * 5.,
                        if index < 3 { 2.3 } else { -2.3 },
                        0.4,
                    ),
                })
                .collect::<Vec<_>>();
            sync(
                &mut commands,
                &mut previous,
                &mut labels,
                &children,
                unit_entity,
                &slots,
                Style {
                    assets: &assets,
                    material: &assets.background,
                    size: 1.6,
                },
            );
        }
    }
}
/// Waiting passengers visibly fidget as the station approaches overload.
pub(super) fn impatience(
    time: Res<Time<Virtual>>,
    mut phase: Local<f32>,
    stations: Query<(&StationQueue, &crate::game::state::Overcrowding)>,
    mut glyphs: Query<(&ChildOf, &PassengerVisual, &mut Transform)>,
) {
    *phase = (*phase + time.delta_secs() * 18.).rem_euclid(std::f32::consts::TAU);
    for (parent, glyph, mut transform) in &mut glyphs {
        let Ok((queue, pressure)) = stations.get(parent.parent()) else {
            continue;
        };
        let amplitude = if queue.overcrowded() {
            pressure.fraction() * 0.18
        } else {
            0.
        };
        let angle = amplitude * (*phase + glyph.slot as f32 * 2.4).sin();
        transform.rotation = Quat::from_rotation_z(angle);
    }
}

pub(super) fn reveal(
    time: Res<Time<Real>>,
    state: Res<State<crate::game::state::GameState>>,
    mut commands: Commands,
    mut glyphs: Query<(Entity, &mut Reveal, &mut Transform)>,
) {
    if *state.get() == crate::game::state::GameState::Photo {
        return;
    }
    for (entity, mut reveal, mut transform) in &mut glyphs {
        reveal.elapsed = (reveal.elapsed + time.delta_secs()).min(0.18);
        let progress = reveal.elapsed / 0.18;
        let size = reveal.size * progress * progress * (3. - 2. * progress);
        transform.scale = Vec3::new(size.max(0.001), size.max(0.001), 1.);
        if reveal.elapsed >= 0.18 {
            commands.entity(entity).remove::<Reveal>();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::passengers::Passenger;
    fn glyphs(world: &mut World, host: Entity) -> Vec<(usize, Entity, Shape)> {
        let mut result = world
            .query::<(Entity, &ChildOf, &PassengerVisual)>()
            .iter(world)
            .filter(|(_, parent, _)| parent.parent() == host)
            .map(|(entity, _, glyph)| (glyph.slot, entity, glyph.destination))
            .collect::<Vec<_>>();
        result.sort_by_key(|(slot, _, _)| *slot);
        result
    }
    #[test]
    fn large_queue_reconciliation_preserves_slots_and_unrelated_children() {
        let mut app = App::new();
        app.add_plugins(crate::test_support::minimal_plugins())
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<ColorMaterial>>()
            .init_resource::<crate::presentation::palette::LineMaterials>()
            .add_systems(Startup, super::super::setup_assets)
            .add_systems(PostUpdate, draw_passengers);
        let station = app
            .world_mut()
            .spawn({
                let mut value = StationQueue::default();
                value.passengers = vec![Passenger::new(Shape::Square); 4096].into();
                value
            })
            .id();
        let other = app
            .world_mut()
            .spawn({
                let mut value = StationQueue::default();
                value.passengers = [Passenger::new(Shape::Circle)].into();
                value
            })
            .id();
        let decoration = app
            .world_mut()
            .spawn((ChildOf(station), Transform::default()))
            .id();
        app.update();
        let before = glyphs(app.world_mut(), station);
        assert_eq!(before.len(), QUEUE_GLYPH_LIMIT + 1);
        assert_eq!(
            app.world_mut()
                .query::<&PassengerCount>()
                .single(app.world())
                .unwrap()
                .count,
            4096 - QUEUE_GLYPH_LIMIT
        );
        let other_before = glyphs(app.world_mut(), other);
        let started = std::time::Instant::now();
        for destination in [Shape::Star, Shape::Triangle, Shape::Circle, Shape::Square] {
            app.world_mut()
                .get_mut::<StationQueue>(station)
                .unwrap()
                .passengers[0]
                .destination = destination;
            app.update();
        }
        eprintln!("4096 glyphs, four reconciliations: {:?}", started.elapsed());
        let after = glyphs(app.world_mut(), station);
        assert_eq!(after.len(), before.len());
        assert_eq!(&after[1..], &before[1..]);
        assert_eq!(after[0].2, Shape::Square);
        assert_eq!(glyphs(app.world_mut(), other), other_before);
        assert!(app.world().get_entity(decoration).is_ok());
        assert_eq!(
            app.world()
                .get::<StationQueue>(station)
                .unwrap()
                .passengers
                .len(),
            4096
        );
    }

    #[test]
    fn overflowing_queues_show_all_destination_counts_and_remove_them_after_relief() {
        let mut app = App::new();
        app.add_plugins(crate::test_support::minimal_plugins())
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<ColorMaterial>>()
            .init_resource::<crate::presentation::palette::LineMaterials>()
            .add_systems(Startup, super::super::setup_assets)
            .add_systems(PostUpdate, draw_passengers);
        let station = app
            .world_mut()
            .spawn({
                let mut value = StationQueue::default();
                value.passengers =
                    std::iter::repeat_n(Passenger::new(Shape::Square), QUEUE_GLYPH_LIMIT)
                        .chain(Shape::ALL.into_iter().map(Passenger::new))
                        .collect();
                value
            })
            .id();
        app.update();
        assert_eq!(
            glyphs(app.world_mut(), station).len(),
            QUEUE_GLYPH_LIMIT + Shape::ALL.len()
        );
        assert_eq!(
            app.world_mut()
                .query::<&PassengerCount>()
                .iter(app.world())
                .count(),
            Shape::ALL.len()
        );
        assert!(
            app.world_mut()
                .query::<&Text2d>()
                .iter(app.world())
                .all(|text| text.0 == "1")
        );
        app.world_mut()
            .get_mut::<StationQueue>(station)
            .unwrap()
            .passengers
            .truncate(QUEUE_GLYPH_LIMIT);
        app.update();
        assert_eq!(glyphs(app.world_mut(), station).len(), QUEUE_GLYPH_LIMIT);
        assert_eq!(
            app.world_mut()
                .query::<&PassengerCount>()
                .iter(app.world())
                .count(),
            0
        );
    }
    #[test]
    fn impatient_queue_symbols_freeze_in_pause_and_photo_and_settle_after_relief() {
        let mut app = App::new();
        app.add_plugins((
            crate::test_support::minimal_plugins(),
            bevy::state::app::StatesPlugin,
        ))
        .insert_state(crate::game::state::GameState::Playing)
        .insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_millis(30),
        ))
        .add_systems(
            Update,
            impatience.run_if(crate::game::state::simulation_running),
        );
        let host = app
            .world_mut()
            .spawn((
                {
                    let mut value = StationQueue::default();
                    value.passengers = vec![Passenger::new(Shape::Square); 7].into();
                    value
                },
                crate::game::state::Overcrowding { seconds: 25. },
            ))
            .id();
        let glyph = app
            .world_mut()
            .spawn((
                ChildOf(host),
                PassengerVisual {
                    slot: 0,
                    destination: Shape::Square,
                },
                Transform::default(),
            ))
            .id();
        let carriage = app.world_mut().spawn_empty().id();
        let riding = app
            .world_mut()
            .spawn((
                ChildOf(carriage),
                PassengerVisual {
                    slot: 0,
                    destination: Shape::Square,
                },
                Transform::default(),
            ))
            .id();
        app.update();
        app.update();
        let rotation = app.world().get::<Transform>(glyph).unwrap().rotation;
        assert_ne!(rotation, Quat::IDENTITY);
        assert_eq!(
            app.world().get::<Transform>(riding).unwrap().rotation,
            Quat::IDENTITY
        );
        for state in [
            crate::game::state::GameState::Paused,
            crate::game::state::GameState::Photo,
        ] {
            app.world_mut()
                .resource_mut::<NextState<crate::game::state::GameState>>()
                .set(state);
            for _ in 0..5 {
                app.update();
            }
            assert_eq!(
                app.world().get::<Transform>(glyph).unwrap().rotation,
                rotation
            );
        }
        app.world_mut()
            .get_mut::<StationQueue>(host)
            .unwrap()
            .passengers
            .pop_back();
        app.world_mut()
            .resource_mut::<NextState<crate::game::state::GameState>>()
            .set(crate::game::state::GameState::Playing);
        app.update();
        assert_eq!(
            app.world().get::<Transform>(glyph).unwrap().rotation,
            Quat::IDENTITY
        );
        assert!(
            app.world()
                .get::<crate::game::state::Overcrowding>(host)
                .unwrap()
                .seconds
                > 0.
        );
    }

    #[test]
    fn new_symbols_ease_in_once_and_freeze_during_photo_capture() {
        let mut app = App::new();
        app.add_plugins((
            crate::test_support::minimal_plugins(),
            bevy::state::app::StatesPlugin,
        ))
        .insert_state(crate::game::state::GameState::Playing)
        .insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_millis(90),
        ))
        .add_systems(Update, reveal);
        let entity = app
            .world_mut()
            .spawn((
                Reveal {
                    elapsed: 0.,
                    size: 3.2,
                },
                Transform::default(),
            ))
            .id();
        app.update();
        app.update();
        let halfway = app.world().get::<Transform>(entity).unwrap().scale;
        assert!((halfway.x - 1.6).abs() < 0.001);
        app.world_mut()
            .resource_mut::<NextState<crate::game::state::GameState>>()
            .set(crate::game::state::GameState::Photo);
        app.update();
        assert_eq!(app.world().get::<Transform>(entity).unwrap().scale, halfway);
        app.world_mut()
            .resource_mut::<NextState<crate::game::state::GameState>>()
            .set(crate::game::state::GameState::Playing);
        app.update();
        assert_eq!(
            app.world().get::<Transform>(entity).unwrap().scale,
            Vec3::new(3.2, 3.2, 1.)
        );
        assert!(app.world().get::<Reveal>(entity).is_none());
    }
    #[test]
    fn appending_or_removing_passengers_preserves_unchanged_station_and_carriage_slots() {
        let mut app = App::new();
        app.add_plugins(crate::test_support::minimal_plugins())
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<ColorMaterial>>()
            .init_resource::<crate::presentation::palette::LineMaterials>()
            .add_systems(Startup, super::super::setup_assets)
            .add_systems(PostUpdate, draw_passengers);
        let station = app
            .world_mut()
            .spawn({
                let mut value = StationQueue::default();
                value.passengers = [
                    Passenger::new(Shape::Triangle),
                    Passenger::new(Shape::Circle),
                ]
                .into();
                value
            })
            .id();
        let train = app
            .world_mut()
            .spawn(Onboard {
                passengers: vec![Passenger::new(Shape::Square); 6],
                capacity: 12,
            })
            .id();
        let first = app.world_mut().spawn(TrainUnit { train, index: 0 }).id();
        let second = app.world_mut().spawn(TrainUnit { train, index: 1 }).id();
        app.update();
        let before = glyphs(app.world_mut(), station);
        let before_train = glyphs(app.world_mut(), first);
        assert_eq!(before.len(), 2);
        assert_eq!(before_train.len(), 6);
        app.world_mut()
            .get_mut::<StationQueue>(station)
            .unwrap()
            .passengers
            .push_back(Passenger::new(Shape::Star));
        app.world_mut()
            .get_mut::<Onboard>(train)
            .unwrap()
            .passengers
            .push(Passenger::new(Shape::Triangle));
        app.update();
        let after = glyphs(app.world_mut(), station);
        assert_eq!(&after[..2], before.as_slice());
        assert_eq!(glyphs(app.world_mut(), first), before_train);
        assert_eq!(glyphs(app.world_mut(), second).len(), 1);
        app.world_mut()
            .get_mut::<StationQueue>(station)
            .unwrap()
            .passengers
            .pop_back();
        app.world_mut()
            .get_mut::<Onboard>(train)
            .unwrap()
            .passengers
            .pop();
        app.update();
        assert_eq!(glyphs(app.world_mut(), station), before);
        assert_eq!(glyphs(app.world_mut(), first), before_train);
        assert!(glyphs(app.world_mut(), second).is_empty());
    }
}

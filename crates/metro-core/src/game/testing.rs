//! Test-only fault injection and schedule probes, absent from normal builds.
use bevy::prelude::*;
pub fn clock_schedule() -> Schedule {
    let mut schedule = Schedule::default();
    schedule.set_executor(bevy::ecs::schedule::SingleThreadedExecutor::default());
    schedule.add_systems(super::state::tick_clock);
    schedule
}
pub fn delete_station(world: &mut World, station: Entity) {
    super::creative::delete_station(world, station);
}
pub fn accept_requests(world: &mut World) {
    super::transfers::accept_requests(world);
}
pub fn unload(world: &mut World, source: Entity, station: Entity, carriage: Option<usize>) {
    super::transfers::unload(world, source, station, carriage);
}
pub fn corrupt_demand_phase(world: &mut World, station: Entity, phase: f32) {
    world
        .resource_mut::<super::passengers::PassengerDemand>()
        .clocks
        .insert((station, super::stations::Shape::Square), phase);
}

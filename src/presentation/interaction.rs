//! Shared hit regions used by UI construction and pointer adapters.
use super::{
    input::{MapTool, PointerState},
    vehicle_input::VehicleDragState,
};
use crate::{
    application::session::{InteractionRequest, SessionAction},
    game::{
        creative::{CreativeEditor, EditorTool},
        fleet::StockReservations,
        interchanges::InterchangeUsage,
    },
};

use bevy::prelude::*;

/// Photo and timelapse exports require a stable, committed map.
pub(crate) fn editing_map(world: &World) -> bool {
    world.resource::<PointerState>().draft.is_some()
        || world.resource::<VehicleDragState>().drag.is_some()
        || world.resource::<CreativeEditor>().tool != EditorTool::Routes
}

/// Transient interaction state and reset handling; usable without a window.
pub struct InteractionPlugin;
impl Plugin for InteractionPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<PointerState>()
            .init_resource::<VehicleDragState>()
            .add_observer(reset_interaction);
    }
}

fn reset_interaction(
    event: On<InteractionRequest>,
    mut pointer: ResMut<PointerState>,
    mut drag: ResMut<VehicleDragState>,
    mut reservations: ResMut<StockReservations>,
    mut editor: ResMut<CreativeEditor>,
    interchanges: Res<InterchangeUsage>,
) {
    match *event {
        InteractionRequest::Reset => {
            *pointer = default();
            *drag = default();
        }
        InteractionRequest::LeaveMap => {
            pointer.draft = None;
            pointer.tool = MapTool::Routes;
            *drag = default();
        }
        InteractionRequest::Pause => pointer.draft = None,
        InteractionRequest::UpgradeChosen => {
            pointer.tool = MapTool::Routes;
            pointer.draft = None;
            pointer.error = None;
        }
        InteractionRequest::CreativeTool => {
            pointer.draft = None;
            pointer.hovered = None;
            pointer.tool = MapTool::Routes;
            *drag = default();
        }
        InteractionRequest::PlaceInterchange if interchanges.free > 0 => {
            editor.tool = EditorTool::Routes;
            pointer.draft = None;
            pointer.error = None;
            pointer.tool = if pointer.tool == MapTool::Interchange {
                MapTool::Routes
            } else {
                MapTool::Interchange
            };
        }
        _ => {}
    }
    *reservations = StockReservations {
        locomotives: drag.reserved_locomotive(),
        carriages: drag.reserved_carriage(),
    };
}

#[derive(Component)]
pub struct UiButton {
    pub action: SessionAction,
    pub size: Vec2,
}
impl UiButton {
    pub fn contains(&self, transform: &GlobalTransform, point: Vec2) -> bool {
        contains_rect(transform, point, self.size)
    }
    pub fn contains_minimum(
        &self,
        transform: &GlobalTransform,
        point: Vec2,
        units_per_pixel: f32,
    ) -> bool {
        let scale = transform.affine().matrix3;
        let sx = scale.x_axis.length().max(0.0001);
        let sy = scale.y_axis.length().max(0.0001);
        contains_rect(
            transform,
            point,
            self.size.max(Vec2::new(
                44. * units_per_pixel / sx,
                44. * units_per_pixel / sy,
            )),
        )
    }
}
pub(crate) type Buttons<'w, 's> =
    Query<'w, 's, (Entity, &'static UiButton, &'static GlobalTransform)>;

/// Expanded touch targets may overlap on a compact screen. Prefer a visible
/// button under the pointer and resolve the remaining hits by centre distance.
pub(crate) fn button_at(
    buttons: &Buttons,
    point: Vec2,
    units: f32,
) -> Option<(Entity, SessionAction)> {
    buttons
        .iter()
        .filter(|(_, button, transform)| button.contains_minimum(transform, point, units))
        .map(|(entity, button, transform)| {
            let outside = !button.contains(transform, point);
            let distance = point.distance_squared(transform.translation().truncate());
            (outside, distance, entity, button.action)
        })
        .min_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2)))
        .map(|(_, _, entity, action)| (entity, action))
}

fn contains_rect(transform: &GlobalTransform, point: Vec2, size: Vec2) -> bool {
    let local = transform
        .affine()
        .inverse()
        .transform_point3(point.extend(transform.translation().z))
        .truncate()
        .abs();
    local.x <= size.x * 0.5 && local.y <= size.y * 0.5
}
#[derive(Component)]
pub(crate) struct UiHover {
    pub(crate) text: &'static str,
    pub(crate) size: Vec2,
}
impl UiHover {
    pub(crate) fn contains(&self, transform: &GlobalTransform, point: Vec2) -> bool {
        contains_rect(transform, point, self.size)
    }
}

//! Small vector controls for rolling stock and station integrations.
use super::UiAssets;
use crate::application::session::SessionAction;
use bevy::prelude::*;
fn rect(
    parent: &mut ChildSpawnerCommands,
    assets: &UiAssets,
    position: Vec2,
    size: Vec2,
    fill: bool,
    z: f32,
) {
    parent.spawn((
        Mesh2d(assets.square.clone()),
        MeshMaterial2d(if fill {
            assets.ink.clone()
        } else {
            assets.background.clone()
        }),
        Transform::from_xyz(position.x, position.y, z).with_scale(size.extend(1.)),
    ));
}
pub(super) fn draw(parent: &mut ChildSpawnerCommands, assets: &UiAssets, action: SessionAction) {
    match action {
        SessionAction::DeployTrain | SessionAction::AttachCarriage => {
            rect(parent, assets, Vec2::ZERO, Vec2::new(27., 15.), true, 0.2);
            rect(parent, assets, Vec2::ZERO, Vec2::new(23., 11.), false, 0.3);
            for x in [-7., 0., 7.] {
                rect(
                    parent,
                    assets,
                    Vec2::new(x, 0.),
                    Vec2::new(3., 6.),
                    true,
                    0.4,
                );
            }
            if action == SessionAction::DeployTrain {
                rect(
                    parent,
                    assets,
                    Vec2::new(11., 0.),
                    Vec2::new(4., 11.),
                    true,
                    0.4,
                );
            } else {
                for x in [-15., 15.] {
                    rect(
                        parent,
                        assets,
                        Vec2::new(x, 0.),
                        Vec2::new(3., 2.),
                        true,
                        0.2,
                    );
                }
            }
        }
        SessionAction::RecallTrain => {
            rect(
                parent,
                assets,
                Vec2::new(0., -8.),
                Vec2::new(26., 2.),
                true,
                0.2,
            );
            rect(
                parent,
                assets,
                Vec2::new(0., 3.),
                Vec2::new(2., 15.),
                true,
                0.2,
            );
            for (x, angle) in [
                (-3., -std::f32::consts::FRAC_PI_4),
                (3., std::f32::consts::FRAC_PI_4),
            ] {
                parent.spawn((
                    Mesh2d(assets.square.clone()),
                    MeshMaterial2d(assets.ink.clone()),
                    Transform::from_xyz(x, -1., 0.2)
                        .with_rotation(Quat::from_rotation_z(angle))
                        .with_scale(Vec3::new(2., 9., 1.)),
                ));
            }
        }
        SessionAction::PlaceInterchange => {
            for (radius, fill, z) in [
                (12., true, 0.2),
                (10., false, 0.3),
                (7., true, 0.4),
                (5., false, 0.5),
            ] {
                parent.spawn((
                    Mesh2d(assets.circle.clone()),
                    MeshMaterial2d(if fill {
                        assets.ink.clone()
                    } else {
                        assets.background.clone()
                    }),
                    Transform::from_xyz(0., 0., z).with_scale(Vec3::new(radius, radius, 1.)),
                ));
            }
        }
        _ => {}
    }
}
pub(super) fn hint(action: SessionAction) -> Option<&'static str> {
    match action {
        SessionAction::DeployTrain => {
            Some("Locomotiva · Arraste até uma linha ou use L para alocar")
        }
        SessionAction::AttachCarriage => Some("Vagão · Arraste até um trem ou use C para acoplar"),
        SessionAction::RecallTrain => Some("Recolher trem da linha selecionada · X"),
        SessionAction::PlaceInterchange => {
            Some("Integração · Selecione e solte sobre uma estação · I")
        }
        _ => None,
    }
}
